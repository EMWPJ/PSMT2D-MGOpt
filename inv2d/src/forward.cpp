// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/hp3_interval.h"
#include "inv2d/probe_random.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/datum.hpp"
#include "inv2d/dp1.hpp"
#include "inv2d/field.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/forward_internal.hpp"
#include "inv2d/rect_cells.hpp"
#include "inv2d/rect_q1.hpp"
#include "inv2d/ps_control.hpp"
#include "inv2d/rect_cell_quadrature.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/lattice.hpp"
#include "inv2d/mesh.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/piecewise.hpp"
#include <algorithm>
#include <array>
#include <regex>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <cerrno>
#include <fstream>
#include <map>
#include <memory>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <stdexcept>
#include <unistd.h>
#include <utility>
#include <vector>
namespace inv2d {
namespace fwd_internal {
void write_u32(std::ostream& out, std::uint32_t v) {
  out.write(reinterpret_cast<const char*>(&v), 4);
}
std::string absolute_path(const std::string& path) {
  if (path.empty() || path[0] == '/') return path;
  char cwd[4096];
  if (getcwd(cwd, sizeof(cwd)) == nullptr) return path;
  return std::string(cwd) + "/" + path;
}
std::string sci(double v, bool precise) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), precise ? "%.17e" : "%.10e", v);
  return buf;
}
// HP3 material is consumed both in double SIGQ/SACC and float SIGV/SIGE.
// Preflight both representations before touching a retained factor bank.
bool cell_material_representable(double log10rho) {
  if(!std::isfinite(log10rho))return false;
  const double rho=std::pow(10.,log10rho),sigma=std::pow(10.,-log10rho);
  if(!std::isfinite(rho)||!(rho>0)||!std::isfinite(sigma)||!(sigma>0)||
     sigma>std::numeric_limits<float>::max())return false;
  const float stored_sigma=static_cast<float>(sigma);
  return std::isfinite(stored_sigma)&&stored_sigma>0;
}
bool valid_element_orders(const ForwardMesh& mesh,const ForwardRequest& request,std::string& error){
  if(request.element_orders.empty())return true;
  if(request.forward_discretization!="hp3"||request.element_orders.size()!=mesh.attr.size()){
    error="research element_orders requires HP3 and exactly ntri entries";return false;
  }
  for(int order:request.element_orders)if(order!=2&&order!=4){error="research element_orders permits only 2 or 4";return false;}
  // Native exact-station HP24 requires the underground station star to be P4.
  // Validate all indices before inspecting that star; explicit maps need not
  // contain the production default's extra two edge-expansion rings.
  if(mesh.y.size()!=mesh.z.size()||mesh.y.size()!=mesh.rho.size()||mesh.tri.size()%3||mesh.attr.size()!=mesh.tri.size()/3){error="invalid explicit-order mesh dimensions";return false;}
  for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid explicit-order triangle index";return false;}
  std::vector<unsigned char> station(mesh.y.size(),0);
  for(int v:mesh.station){if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid explicit-order station index";return false;}station[v]=1;}
  for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0&&request.element_orders[t]!=4)
    for(int j=0;j<3;++j)if(station[mesh.tri[3*t+j]]){error="explicit orders require P4 on underground station-star triangles";return false;}
  return true;
}
Q1Stencil q1_stencil(const RectQ1& grid,double y,double z){Q1Stencil s;grid.local_weights(y,z,s.ids,s.weights);return s;}
double q1_stencil_value(const Q1Stencil& s,const std::vector<double>& m,double background){
  if(s.ids[0]<0)return background;long double value=0;for(int j=0;j<4;++j)value+=static_cast<long double>(s.weights[j])*m[s.ids[j]];return static_cast<double>(value);
}
bool q1_preflight(const ForwardMesh& mesh,const std::vector<double>& freqs,const ForwardRequest& r,std::string& error){
  if(!r.q1_model)return true;
  if(r.forward_discretization!="hp3"||r.ps_control_model||r.cell_model||r.cell_cut_quadrature||r.geometric_sigma||r.blocks||r.nblock||r.dp1_log10||r.dp1_n||r.element_log10||r.element_n||r.nlevel||r.level_phi||r.phase_log10||r.nphase||r.lattice_grid||r.level_npoint||r.level_elem||r.level_l0||r.level_l1||r.level_gte||r.level_gtm){error="RectQ1 requires exclusive HP3 SIGQ2 material";return false;}
  try{r.q1_model->validate();}catch(const std::exception& ex){error=ex.what();return false;}
  if(!cell_material_representable(r.q1_model->bg_log10_rho)){error="unrepresentable Q1 background";return false;}
  for(double v:r.q1_model->log10_rho)if(!cell_material_representable(v)){error="unrepresentable Q1 material";return false;}
  if(mesh.y.empty()||mesh.attr.empty()||mesh.y.size()!=mesh.z.size()||mesh.y.size()!=mesh.rho.size()||mesh.tri.size()%3||mesh.attr.size()!=mesh.tri.size()/3||mesh.y.size()>static_cast<size_t>(std::numeric_limits<int>::max())||mesh.attr.size()>static_cast<size_t>(std::numeric_limits<int>::max()/100)){error="invalid Q1 forward mesh dimensions";return false;}
  for(size_t i=0;i<mesh.y.size();++i)if(!std::isfinite(mesh.y[i])||!std::isfinite(mesh.z[i])||!std::isfinite(mesh.rho[i])||!(mesh.rho[i]>0)){error="invalid Q1 forward vertex";return false;}
  for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid Q1 forward triangle index";return false;}
  std::vector<unsigned char>earth(mesh.y.size(),0);
  for(size_t t=0;t<mesh.attr.size();++t){int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];long double by=static_cast<long double>(mesh.y[b])-mesh.y[a],bz=static_cast<long double>(mesh.z[b])-mesh.z[a],cy=static_cast<long double>(mesh.y[c])-mesh.y[a],cz=static_cast<long double>(mesh.z[c])-mesh.z[a];auto area=by*cz-bz*cy;if(!std::isfinite(area)||area==0){error="invalid Q1 forward triangle area";return false;}if(mesh.attr[t]>=0)for(int j=0;j<3;++j)earth[mesh.tri[3*t+j]]=1;}
  if(freqs.empty()||mesh.station.empty()||!std::isfinite(r.side_sigma)||!(r.side_sigma>0)||!std::isfinite(r.side_depth_left)||!std::isfinite(r.side_depth_right)){error="invalid Q1 forward frequencies/stations/boundary";return false;}
  for(double f:freqs)if(!std::isfinite(f)||!(f>0)){error="invalid Q1 frequency";return false;}
  for(int v:mesh.station)if(v<0||static_cast<size_t>(v)>=mesh.y.size()||!earth[v]){error="invalid Q1 station support";return false;}
  // Inspect without switching the global module/closing someone else's bank.
  void* lib=dlopen(r.lib_path.c_str(),RTLD_NOW|RTLD_LOCAL);if(!lib){error="cannot inspect Q1 HP3 library";return false;}
  typedef int(*Capability)();typedef int(*Available)(const char*);
  auto cap=reinterpret_cast<Capability>(dlsym(lib,"mt2d_hp3_adjoint_version"));auto available=reinterpret_cast<Available>(dlsym(lib,"mt2d_solver_available"));
  bool supported=cap&&(cap()==1||cap()==2)&&available&&available("pardiso")&&dlsym(lib,"mt2d_run_freqs");dlclose(lib);if(!supported){error="Q1 HP3/Pardiso capability unavailable";return false;}
  return true;
}

// Compact earth-only QP rows. Parent IDs index the shared immutable source
// triangles; no nine repeated global indices are stored for each point.
double ps_row_value(const PSControlBasis& basis,int parent,const double* w,const std::vector<double>& c){
  if(parent<0)throw std::invalid_argument("PS control point outside source basis");
  const auto& tri=basis.mesh().tri;long double value=0;
  for(int k=0;k<3;++k)for(int j=0;j<3;++j)value+=static_cast<long double>(w[3*k+j])*c[3*tri[3*parent+k]+j];
  const double result=static_cast<double>(value);if(!std::isfinite(result))throw std::invalid_argument("nonfinite PS field");return result;
}
int ps_point_row(const PSControlBasis& basis,double y,double z,int hint,std::array<double,9>& w){
  int parent=basis.locate(y,z,hint);
  if(parent<0||!basis.weights(parent,y,z,w))throw std::invalid_argument("PS material point outside source basis");
  for(double x:w)if(!std::isfinite(x))throw std::invalid_argument("nonfinite PS material weights");return parent;
}
bool ps_control_preflight(const ForwardMesh& mesh,const std::vector<double>&freqs,const ForwardRequest&r,std::string&error){
  if(!r.ps_control_model)return true;
  if(r.forward_discretization!="hp3"||r.q1_model||r.cell_model||r.cell_cut_quadrature||r.geometric_sigma||r.blocks||r.nblock||r.dp1_log10||r.dp1_n||r.element_log10||r.element_n||r.nlevel||r.level_phi||r.phase_log10||r.nphase||r.lattice_grid||r.level_npoint||r.level_elem||r.level_l0||r.level_l1||r.level_gte||r.level_gtm){error="PS controls require exclusive HP3 SIGQ2 material";return false;}
  const auto& model=*r.ps_control_model;
  if(model.log10_rho.size()!=static_cast<size_t>(model.basis.parameter_count())){error="PS control model size mismatch";return false;}
  for(double c:model.log10_rho)if(!cell_material_representable(c)){error="unrepresentable PS control";return false;}
  if(mesh.y.empty()||mesh.attr.empty()||mesh.y.size()!=mesh.z.size()||mesh.y.size()!=mesh.rho.size()||mesh.tri.size()%3||mesh.attr.size()!=mesh.tri.size()/3||mesh.y.size()>static_cast<size_t>(std::numeric_limits<int>::max())||mesh.attr.size()>static_cast<size_t>(std::numeric_limits<int>::max()/100)){error="invalid PS forward mesh dimensions";return false;}
  for(size_t i=0;i<mesh.y.size();++i)if(!std::isfinite(mesh.y[i])||!std::isfinite(mesh.z[i])||!std::isfinite(mesh.rho[i])||!(mesh.rho[i]>0)){error="invalid PS forward vertex";return false;}
  for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid PS forward index";return false;}
  std::vector<unsigned char> earth(mesh.y.size(),0);
  for(size_t t=0;t<mesh.attr.size();++t){int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];long double area=(static_cast<long double>(mesh.y[b])-mesh.y[a])*(static_cast<long double>(mesh.z[c])-mesh.z[a])-(static_cast<long double>(mesh.z[b])-mesh.z[a])*(static_cast<long double>(mesh.y[c])-mesh.y[a]);if(!std::isfinite(area)||area==0){error="invalid PS forward area";return false;}if(mesh.attr[t]>=0)for(int j=0;j<3;++j)earth[mesh.tri[3*t+j]]=1;}
  if(mesh.station.empty()||freqs.empty()||!std::isfinite(r.side_sigma)||!(r.side_sigma>0)||!std::isfinite(r.side_depth_left)||!std::isfinite(r.side_depth_right)){error="invalid PS frequencies/stations/boundary";return false;}
  for(double f:freqs)if(!std::isfinite(f)||!(f>0)){error="invalid PS frequency";return false;}
  for(int v:mesh.station)if(v<0||static_cast<size_t>(v)>=mesh.y.size()||!earth[v]){error="invalid PS station support";return false;}
  void* lib=dlopen(r.lib_path.c_str(),RTLD_NOW|RTLD_LOCAL);if(!lib){error="cannot inspect PS HP3 library";return false;}
  typedef int(*Cap)();typedef int(*Available)(const char*);auto cap=reinterpret_cast<Cap>(dlsym(lib,"mt2d_hp3_adjoint_version"));auto available=reinterpret_cast<Available>(dlsym(lib,"mt2d_solver_available"));
  bool good=cap&&(cap()==1||cap()==2)&&available&&available("pardiso")&&dlsym(lib,"mt2d_run_freqs");dlclose(lib);if(!good){error="PS HP3/Pardiso capability unavailable";return false;}return true;
}
// Match the frozen HP3 station star plus two shared-edge expansion rings.
// Geometry only: neither the cell model values nor interfaces select FE order.
std::vector<int> fixed_hp3_cut_orders(const ForwardMesh& mesh){
  const size_t nt=mesh.attr.size();std::vector<int> high(nt,0),orders(nt,2);
  std::vector<unsigned char> station(mesh.y.size(),0);for(int v:mesh.station)station[v]=1;
  std::map<std::pair<int,int>,std::vector<int>> edges;
  for(size_t t=0;t<nt;++t)for(int j=0;j<3;++j){
    const int a=mesh.tri[3*t+j],b=mesh.tri[3*t+(j+1)%3];
    if(station[a])high[t]=1;
    edges[std::minmax(a,b)].push_back(static_cast<int>(t));
  }
  std::vector<std::pair<int,int>> adjacent;
  adjacent.reserve(edges.size());for(const auto& edge:edges)if(edge.second.size()==2)adjacent.emplace_back(edge.second[0],edge.second[1]);
  for(int ring=0;ring<2;++ring){auto next=high;for(const auto& edge:adjacent){if(high[edge.first])next[edge.second]=1;if(high[edge.second])next[edge.first]=1;}high.swap(next);}
  for(size_t t=0;t<nt;++t)if(high[t])orders[t]=4;
  return orders;
}
// SHA-256 over canonical little-endian binary arrays (same mesh binding as Python).
std::string sha256(const std::vector<unsigned char>& input) {
  static const std::uint32_t k[64]={0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
  auto bytes=input;std::uint64_t bits=static_cast<std::uint64_t>(bytes.size())*8;
  bytes.push_back(128);while(bytes.size()%64!=56)bytes.push_back(0);for(int i=7;i>=0;--i)bytes.push_back(static_cast<unsigned char>(bits>>(8*i)));
  std::uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  auto r=[](std::uint32_t v,int n){return (v>>n)|(v<<(32-n));};
  for(size_t p=0;p<bytes.size();p+=64){std::uint32_t w[64];for(int i=0;i<16;++i){w[i]=0;for(int j=0;j<4;++j)w[i]=(w[i]<<8)|bytes[p+4*i+j];}for(int i=16;i<64;++i)w[i]=w[i-16]+(r(w[i-15],7)^r(w[i-15],18)^(w[i-15]>>3))+w[i-7]+(r(w[i-2],17)^r(w[i-2],19)^(w[i-2]>>10));
    std::uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],v=h[7];for(int i=0;i<64;++i){auto t=v+(r(e,6)^r(e,11)^r(e,25))+((e&f)^(~e&g))+k[i]+w[i];auto u=(r(a,2)^r(a,13)^r(a,22))+((a&b)^(a&c)^(b&c));v=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;}h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=v;}
  std::string out;for(auto v:h){char part[9];std::snprintf(part,sizeof(part),"%08x",v);out+=part;}return out;
}
template<class T> void hash_append(std::vector<unsigned char>& bytes,T value){
  const unsigned char* p=reinterpret_cast<const unsigned char*>(&value);const unsigned one=1;
  if(*reinterpret_cast<const unsigned char*>(&one))bytes.insert(bytes.end(),p,p+sizeof(T));else for(size_t i=sizeof(T);i>0;--i)bytes.push_back(p[i-1]);
}
std::string order_hash(const std::vector<int>& orders){std::vector<unsigned char>b;hash_append(b,static_cast<std::uint64_t>(orders.size()));for(int p:orders)hash_append(b,static_cast<std::uint32_t>(p));return sha256(b);}
std::string cut_mesh_hash(const ForwardMesh& mesh){std::vector<unsigned char>b;for(size_t i=0;i<mesh.y.size();++i){hash_append(b,mesh.y[i]);hash_append(b,mesh.z[i]);}for(int v:mesh.tri)hash_append(b,static_cast<std::int64_t>(v));return sha256(b);}
std::string cut_model_hash(const RectCells& cells){std::vector<unsigned char>b;for(auto* v:{&cells.y_edges,&cells.z_edges,&cells.log10_rho}){hash_append(b,static_cast<std::uint64_t>(v->size()));for(double x:*v)hash_append(b,x);}hash_append(b,cells.background_log10);return sha256(b);}
void quad_point(double y0, double z0, double y1, double z1, double y2, double z2, int q, double& y, double& z) {
  double a = 0, b = 0, c = 0;
  dp1_barycentric(q, a, b, c);
  y = a * y0 + b * y1 + c * y2;
  z = a * z0 + b * z1 + c * z2;
}
// Identical child-triangle and tensor Gauss order to composite_rule(1).
void hp3_rule(int q, double& a, double& b, double& c, double* weight = nullptr) {
  static const double g[5]={-.90617984593866399,-.53846931010568311,0.,.53846931010568311,.90617984593866399};
  static const double w[5]={.23692688505618942,.47862867049936619,.568888888888889,.47862867049936619,.23692688505618942};
  static const double child[4][3][3]={{{1,0,0},{.5,.5,0},{.5,0,.5}},{{.5,.5,0},{0,1,0},{0,.5,.5}},{{.5,0,.5},{0,.5,.5},{0,0,1}},{{.5,.5,0},{0,.5,.5},{.5,0,.5}}};
  int k=q/25,i=(q%25)/5,j=q%5;
  double u=(1+g[i])*(1+g[j])*.25,v=(1+g[i])*(1-g[j])*.25,r=1-u-v;
  a=u*child[k][0][0]+v*child[k][1][0]+r*child[k][2][0];
  b=u*child[k][0][1]+v*child[k][1][1]+r*child[k][2][1];
  c=u*child[k][0][2]+v*child[k][1][2]+r*child[k][2][2];
  if(weight)*weight=(1+g[i])*w[i]*w[j]*.25/4.;
}
void material_point(double y0,double z0,double y1,double z1,double y2,double z2,int q,bool hp3,double& y,double& z){
  if(!hp3){quad_point(y0,z0,y1,z1,y2,z2,q,y,z);return;}
  double a,b,c;hp3_rule(q,a,b,c);y=a*y0+b*y1+c*y2;z=a*z0+b*z1+c*z2;
}

bool prepare_ps_cache(const ForwardMesh& mesh,const PSControlModel& model,PSControlCache& out,std::string&error){
  try{
    const size_t nt=mesh.attr.size(),nv=mesh.y.size();PSControlCache c;
    c.qbase.assign(nt,-1);c.vparent.assign(nv,-1);c.vw.assign(nv*9,0);c.eparent.assign(nt*3,-1);c.ew.assign(nt*27,0);
    size_t ne=0;for(int a:mesh.attr)ne+=a>=0;c.qparent.reserve(ne*100);c.qw.reserve(ne*900);
    std::vector<double> y(nv),z(nv);for(size_t v=0;v<nv;++v){y[v]=std::strtod(sci(mesh.y[v],true).c_str(),nullptr);z[v]=std::strtod(sci(mesh.z[v],true).c_str(),nullptr);}
    for(size_t t=0;t<nt;++t)if(mesh.attr[t]>=0){
      int a=mesh.tri[3*t],b=mesh.tri[3*t+1],d=mesh.tri[3*t+2],hint=-1;std::array<double,9>w;
      c.qbase[t]=static_cast<int>(c.qparent.size());
      for(int v:{a,b,d})if(c.vparent[v]<0){c.vparent[v]=ps_point_row(model.basis,y[v],z[v],hint,w);std::copy(w.begin(),w.end(),c.vw.begin()+9*v);}
      for(int q=0;q<100;++q){double x,zz;material_point(y[a],z[a],y[b],z[b],y[d],z[d],q,true,x,zz);hint=ps_point_row(model.basis,x,zz,hint,w);c.qparent.push_back(hint);c.qw.insert(c.qw.end(),w.begin(),w.end());}
      double cy=0,cz=0;for(int v:{a,b,d}){cy+=y[v]/3.;cz+=z[v]/3.;}
      double coord_scale=1;for(int v:{a,b,d})coord_scale=std::max(coord_scale,std::max(std::abs(y[v]),std::abs(z[v])));
      for(int j=0;j<3;++j){int u=mesh.tri[3*t+(j+1)%3],v=mesh.tri[3*t+(j+2)%3];double x=.5*(y[u]+y[v]),zz=.5*(z[u]+z[v]);double eta=std::max(1e-6,64*std::numeric_limits<double>::epsilon()*coord_scale/std::max(1e-300,std::hypot(cy-x,cz-zz)));if(eta>1e-3)throw std::invalid_argument("PS edge coordinate resolution insufficient");x+=eta*(cy-x);zz+=eta*(cz-zz);c.eparent[3*t+j]=ps_point_row(model.basis,x,zz,hint,w);std::copy(w.begin(),w.end(),c.ew.begin()+9*(3*t+j));}
    }
    out=std::move(c);return true;
  }catch(const std::exception&ex){error=ex.what();return false;}
}
bool valid_ps_samples(const PSControlModel& model,const PSControlCache& c,std::string&error){
  try{for(size_t i=0;i<c.qparent.size();++i)if(!cell_material_representable(ps_row_value(model.basis,c.qparent[i],c.qw.data()+9*i,model.log10_rho)))throw std::invalid_argument("unrepresentable PS quadrature material");
    for(size_t i=0;i<c.vparent.size();++i)if(c.vparent[i]>=0&&!cell_material_representable(ps_row_value(model.basis,c.vparent[i],c.vw.data()+9*i,model.log10_rho)))throw std::invalid_argument("unrepresentable PS vertex material");
    for(size_t i=0;i<c.eparent.size();++i)if(c.eparent[i]>=0&&!cell_material_representable(ps_row_value(model.basis,c.eparent[i],c.ew.data()+9*i,model.log10_rho)))throw std::invalid_argument("unrepresentable PS edge material");return true;
  }catch(const std::exception&ex){error=ex.what();return false;}
}
void ps_row_scatter(const PSControlBasis& basis,int parent,const double*w,double scale,std::vector<double>&out){
  const auto& tri=basis.mesh().tri;for(int k=0;k<3;++k)for(int j=0;j<3;++j)out[3*tri[3*parent+k]+j]+=scale*w[3*k+j];
}
bool execution_number(const std::string& json,const std::string& key,double& value){
  std::smatch match;
  if(!std::regex_search(json,match,std::regex(std::string(1, char(34))+key+char(34)+R"(\s*:\s*([-+0-9.eE]+))")))return false;
  try{value=std::stod(match[1]);return std::isfinite(value);}catch(...){return false;}
}
int load_station_file(const std::string& dir, double freq, std::vector<Prediction>& rows, std::string& error, bool hp3) {
  std::ifstream st(dir + "/2dmt_station_results");
  std::ifstream tp(dir + "/2dmt_tipper");
  if (!st || (!tp && !hp3)) {
    error = "no station responses returned";
    return 1;
  }
  std::string line;
  while (std::getline(st, line)) {
    if (line.empty()) continue;
    std::istringstream in(line);
    Prediction p;
    double id = 0, z = 0;
    in >> id >> p.y_m >> z >> p.rho_te >> p.rho_tm >> p.phase_te >> p.phase_tm;
    if (!in) {
      error = "failed to read station table";
      return 1;
    }
    p.phase_te = fold_te(-p.phase_te);
    p.phase_tm = fold_tm(-p.phase_tm);
    p.freq_hz = freq;
    rows.push_back(p);
  }
  if(hp3 && !tp)return rows.empty()?1:0;
  size_t i = 0;
  while (std::getline(tp, line)) {
    if (line.empty()) continue;
    if (i >= rows.size()) {
      error = "tipper count mismatch";
      return 1;
    }
    std::istringstream in(line);
    double id = 0, y = 0, z = 0;
    in >> id >> y >> z >> rows[i].tipper_re >> rows[i].tipper_im;
    if (!in) {
      error = "failed to read tipper data";
      return 1;
    }
    rows[i].tipper_im = -rows[i].tipper_im;
    ++i;
  }
  if (i != rows.size() || rows.empty()) {
    error = "empty stations or tipper count mismatch";
    return 1;
  }
  return 0;
}
// Match frequency by relative tolerance, preferring an exact match.
double frequency_distance(double a, double b) {
  return a > 0. && b > 0. && std::isfinite(a) && std::isfinite(b)
      ? std::abs(a-b)/std::max(a,b)
      : std::numeric_limits<double>::infinity();
}
int nearest_frequency(const std::vector<double>& frequencies, double value) {
  int best=-1;
  double distance=1.e-6;
  for (std::size_t i=0;i<frequencies.size();++i) {
    const double candidate=frequency_distance(frequencies[i],value);
    if (candidate==0.) return static_cast<int>(i);
    if (candidate<=distance) {
      best=static_cast<int>(i);
      distance=candidate;
    }
  }
  return best;
}
// When only_freq < 0, pred spans all frequencies; otherwise pred is for only_freq and draw has length nstat*6.
// For probe >= 0, seeds +/-sqrt(sum sigma^-2) * dF/draw so duplicate physical keys stay additive.
int contribute_phi_draw(const std::vector<Prediction>& pred, int nstat, const std::vector<double>& freqs,
                        const std::vector<Datum>& data, double* draw, int only_freq, double& phi, std::string& error,
                        int probe) {
  if (nstat < 1) {
    error = "station count mismatch";
    return 1;
  }
  const double ln10 = std::log(10.0);
  std::map<int, long double> probe_weight2;
  std::map<int, double> probe_base;
  for (size_t d = 0; d < data.size(); ++d) {
    const Datum& one = data[d];
    const int f = nearest_frequency(freqs,one.freq_hz);
    if (f < 0) {
      error = "data frequency not found in forward frequency list";
      return 1;
    }
    if (only_freq >= 0 && f != only_freq) continue;
    const int base = only_freq >= 0 ? 0 : f * nstat;
    if (base < 0 || base + nstat > static_cast<int>(pred.size())) {
      error = "station count mismatch";
      return 1;
    }
    int s = -1;
    double best = 1.0;
    for (int i = 0; i < nstat; ++i) {
      const double dy = std::abs(pred[static_cast<size_t>(base + i)].y_m - one.x_m);
      if (dy <= 1.0 && (s < 0 || dy < best)) {
        best = dy;
        s = i;
      }
    }
    if (s < 0 || best > 1.0) {
      error = "data location does not match any station";
      return 1;
    }
    const Prediction& p = pred[static_cast<size_t>(base + s)];
    double pred_v = 0, to_raw = 1;
    int slot = 0;
    if (one.q == Quantity::Log10RhoTe) {
      pred_v = std::log10(p.rho_te);
      to_raw = 1.0 / (p.rho_te * ln10);
      slot = 0;
    } else if (one.q == Quantity::PhaseTe) {
      pred_v = p.phase_te;
      to_raw = -1;
      slot = 1;
    } else if (one.q == Quantity::Log10RhoTm) {
      pred_v = std::log10(p.rho_tm);
      to_raw = 1.0 / (p.rho_tm * ln10);
      slot = 2;
    } else if (one.q == Quantity::PhaseTm) {
      pred_v = p.phase_tm;
      to_raw = -1;
      slot = 3;
    } else if (one.q == Quantity::TipperRe) {
      pred_v = p.tipper_re;
      to_raw = 1;
      slot = 4;
    } else if (one.q == Quantity::TipperIm) {
      pred_v = p.tipper_im;
      to_raw = -1;
      slot = 5;
    } else {
      error = "unknown data component";
      return 1;
    }
    const bool phase = one.q == Quantity::PhaseTe || one.q == Quantity::PhaseTm;
    const double r = (phase ? phase_delta(one.value, pred_v) : one.value - pred_v) / one.sigma;
    phi += r * r;
    if (draw != nullptr) {
      const int at = (only_freq >= 0 ? s : (f * nstat + s)) * 6 + slot;
      if (probe >= 0) {
        double sign=0;
        try {sign=data_probe_sign(f,nstat,s,slot,probe);}
        catch(const std::exception& ex){error=ex.what();return 1;}
        const long double inv_sigma = 1.0L / one.sigma;
        auto old = probe_weight2.find(at);
        if (old == probe_weight2.end()) {
          probe_weight2.emplace(at, inv_sigma*inv_sigma);
          probe_base.emplace(at, draw[static_cast<size_t>(at)]);
          // Construct unique physical keys from sign and 1/sigma; merge weights for duplicates.
          draw[static_cast<size_t>(at)] += sign * to_raw / one.sigma;
        } else {
          old->second += inv_sigma*inv_sigma;
          const long double source = sign*
                                     static_cast<long double>(to_raw)*std::sqrt(old->second);
          const double value = static_cast<double>(source);
          if (!std::isfinite(value)) {
            error = "repeated observation probe weight overflow";
            return 1;
          }
          draw[static_cast<size_t>(at)] = probe_base.at(at) + value;
        }
      } else {
        draw[static_cast<size_t>(at)] += -2.0 * r / one.sigma * to_raw;
      }
    }
  }
  return 0;
}
int prepare_sigma_map(const ForwardMesh& mesh, SigmaMap& out, std::string& error, bool hp3) {
  const int n = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  if (mesh.z.size() != mesh.y.size() || mesh.rho.size() != mesh.y.size() || mesh.tri.size() % 3 != 0 ||
      mesh.attr.size() != mesh.tri.size() / 3) {
    error = "mesh size mismatch";
    return 1;
  }
  out.remap.assign(static_cast<size_t>(n), -1);
  std::vector<int> used(static_cast<size_t>(n), 0);
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      const int id = mesh.tri[static_cast<size_t>(3 * t + k)];
      if (id < 0 || id >= n) {
        error = "triangle node index out of bounds";
        return 1;
      }
      used[static_cast<size_t>(id)] = 1;
    }
  }
  int ne = 0;
  for (int i = 0; i < n; ++i)
    if (used[static_cast<size_t>(i)]) out.remap[static_cast<size_t>(i)] = ne++;
  out.earth = Mesh();
  out.earth.y.resize(static_cast<size_t>(ne));
  out.earth.z.resize(static_cast<size_t>(ne));
  out.m.resize(static_cast<size_t>(ne));
  for (int i = 0; i < n; ++i) {
    const int r = out.remap[static_cast<size_t>(i)];
    if (r < 0) continue;
    out.earth.y[static_cast<size_t>(r)] = std::strtod(sci(mesh.y[static_cast<size_t>(i)], hp3).c_str(), nullptr);
    out.earth.z[static_cast<size_t>(r)] = std::strtod(sci(mesh.z[static_cast<size_t>(i)], hp3).c_str(), nullptr);
    out.m[static_cast<size_t>(r)] = std::log10(mesh.rho[static_cast<size_t>(i)]);
  }
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k)
      out.earth.tri.push_back(out.remap[static_cast<size_t>(mesh.tri[static_cast<size_t>(3 * t + k)])]);
  }
  vertex_gradients(out.earth, out.m, out.gy, out.gz);
  out.field.reset(new Field(out.earth, out.m, out.gy, out.gz));
  gradient_jacobian(out.earth, out.jac);
  return 0;
}
int apply_sigma_deriv(const SigmaMap& map, const ForwardMesh& mesh, double rho_min, double rho_max,
                      const std::vector<double>& dquad, const std::vector<double>& dvert, std::vector<double>& dphi_dy,
                      std::string& error, const std::vector<double>* y_mesh, std::vector<double>* raw_log10_gradient, bool hp3, bool raw_only) {
  const int nq = hp3 ? 100 : 25;
  const int n = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  const double ln10 = std::log(10.0);
  if (static_cast<int>(dquad.size()) != ntri * nq || static_cast<int>(dvert.size()) != n || map.field == nullptr) {
    error = "conductivity derivative size mismatch";
    return 1;
  }
  const int ne = static_cast<int>(map.m.size());
  std::vector<double> dphi_dm(static_cast<size_t>(ne), 0.0);
  int earth_tri = 0;
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int q = 0; q < nq; ++q) {
      double y, z;
      material_point(map.earth.y[static_cast<size_t>(map.remap[static_cast<size_t>(id[0])])],
                 map.earth.z[static_cast<size_t>(map.remap[static_cast<size_t>(id[0])])],
                 map.earth.y[static_cast<size_t>(map.remap[static_cast<size_t>(id[1])])],
                 map.earth.z[static_cast<size_t>(map.remap[static_cast<size_t>(id[1])])],
                 map.earth.y[static_cast<size_t>(map.remap[static_cast<size_t>(id[2])])],
                 map.earth.z[static_cast<size_t>(map.remap[static_cast<size_t>(id[2])])], q, hp3, y, z);
      const size_t k = static_cast<size_t>(t) * nq + static_cast<size_t>(q);
      double sig;
      if (!map.sigma_quad.empty()) {
        sig = map.sigma_quad[k];
      } else {
        double mv;
        if (!map.field->value_in_triangle(earth_tri, y, z, mv)) {
          error = "quadrature point outside interpolation triangle";
          return 1;
        }
        sig = std::pow(10.0, -mv);
      }
      if (!map.field->add_value_deriv(earth_tri, y, z, map.jac, dphi_dm, dquad[k] * (-ln10 * sig))) {
        error = "quadrature-point derivative failed";
        return 1;
      }
    }
    ++earth_tri;
  }
  for (int i = 0; i < n; ++i) {
    const int r = map.remap[static_cast<size_t>(i)];
    if (r < 0) continue;
    const double sigv = 1.0 / mesh.rho[static_cast<size_t>(i)];
    dphi_dm[static_cast<size_t>(r)] += dvert[static_cast<size_t>(i)] * (-ln10 * sigv);
  }
  dphi_dy.assign(static_cast<size_t>(n), 0.0);
  if(raw_log10_gradient)raw_log10_gradient->assign(static_cast<size_t>(n),0.0);
  for (int i = 0; i < n; ++i) {
    const int r = map.remap[static_cast<size_t>(i)];
    if (r < 0) continue;
    if(raw_log10_gradient)(*raw_log10_gradient)[static_cast<size_t>(i)]=dphi_dm[static_cast<size_t>(r)];
    if(raw_only)continue; // Native session callers request no bounded-coordinate derivative.
    const double rho = mesh.rho[static_cast<size_t>(i)];
    double chain = 0;
    if (y_mesh != nullptr && static_cast<int>(y_mesh->size()) == n) {
      chain = dm_dy((*y_mesh)[static_cast<size_t>(i)], rho, rho_min, rho_max);
    } else {
      const double yb = y_from_rho(rho, rho_min, rho_max);
      const double e = std::exp(yb);
      const double drho = e * (rho_max - rho_min) / ((1.0 + e) * (1.0 + e));
      chain = drho / (rho * ln10);
    }
    dphi_dy[static_cast<size_t>(i)] = dphi_dm[static_cast<size_t>(r)] * chain;
  }
  return 0;
}
extern "C" int inv2d_on_freq(int ifreq, int nstat, double* draw, void* user) {
  FreqHookCtx* ctx = static_cast<FreqHookCtx*>(user);
  if (ctx == nullptr || ctx->data == nullptr || ctx->freqs == nullptr || ctx->error == nullptr || draw == nullptr) return 1;
  if (ifreq < 0 || ifreq >= static_cast<int>(ctx->freqs->size())) {
    *ctx->error = "Frequency index out of range";
    return 1;
  }
  const char* dir = std::getenv("MT2D_OUT_DIR");
  if (dir == nullptr || dir[0] == '\0') {
    *ctx->error = "Missing MT2D_OUT_DIR";
    return 1;
  }
  std::vector<Prediction> rows;
  if (load_station_file(dir, (*ctx->freqs)[static_cast<size_t>(ifreq)], rows, *ctx->error, std::getenv("MT2D_HP24_ORDERS") && std::getenv("MT2D_HP24_ORDERS")[0]) != 0) return 1;
  if (static_cast<int>(rows.size()) != nstat) {
    *ctx->error = "Station count mismatch";
    return 1;
  }
  double phi = 0;
  return contribute_phi_draw(rows, nstat, *ctx->freqs, *ctx->data, draw, ifreq, phi, *ctx->error);
}
extern "C" int inv2d_on_probe(int ifreq, int iprobe, int nstat, double* draw, void* user) {
  FreqHookCtx* ctx = static_cast<FreqHookCtx*>(user);
  if (ctx == nullptr || ctx->data == nullptr || ctx->freqs == nullptr || ctx->error == nullptr || draw == nullptr) return 1;
  if (ifreq < 0 || ifreq >= static_cast<int>(ctx->freqs->size()) || iprobe < 0) {
    *ctx->error = "Frequency or probe index out of range";
    return 1;
  }
  const char* dir = std::getenv("MT2D_OUT_DIR");
  if (dir == nullptr || dir[0] == '\0') {
    *ctx->error = "Missing MT2D_OUT_DIR";
    return 1;
  }
  std::vector<Prediction> rows;
  if (load_station_file(dir, (*ctx->freqs)[static_cast<size_t>(ifreq)], rows, *ctx->error, std::getenv("MT2D_HP24_ORDERS") && std::getenv("MT2D_HP24_ORDERS")[0]) != 0) return 1;
  if (static_cast<int>(rows.size()) != nstat) {
    *ctx->error = "Station count mismatch";
    return 1;
  }
  double phi = 0;
  return contribute_phi_draw(rows, nstat, *ctx->freqs, *ctx->data, draw, ifreq, phi, *ctx->error, iprobe);
}
extern "C" int inv2d_on_probe_accum(int, int iprobe, const double* dquad, int nquad, const double* dvert, int nvert,
                                   void* user) {
  FreqHookCtx* ctx = static_cast<FreqHookCtx*>(user);
  if (ctx == nullptr || ctx->probe_q == nullptr || ctx->probe_v == nullptr || ctx->error == nullptr || dquad == nullptr ||
      dvert == nullptr || nquad < 1 || nvert < 1 || iprobe < 0 ||
      iprobe >= static_cast<int>(ctx->probe_q->size())) {
    if (ctx != nullptr && ctx->error != nullptr) *ctx->error = "Curvature probe returned no derivatives";
    return 1;
  }
  std::vector<double>& q = (*ctx->probe_q)[static_cast<size_t>(iprobe)];
  std::vector<double>& v = (*ctx->probe_v)[static_cast<size_t>(iprobe)];
  if (q.empty()) {
    q.assign(dquad, dquad + nquad);
    v.assign(dvert, dvert + nvert);
    return 0;
  }
  if (static_cast<int>(q.size()) != nquad || static_cast<int>(v.size()) != nvert) {
    *ctx->error = "Curvature probe derivative size mismatch";
    return 1;
  }
  for (int i = 0; i < nquad; ++i) q[static_cast<size_t>(i)] += dquad[i];
  for (int i = 0; i < nvert; ++i) v[static_cast<size_t>(i)] += dvert[i];
  return 0;
}
}  // namespace fwd_internal
using namespace fwd_internal;
void active_modes(const std::vector<Datum>& data, const std::vector<double>& freqs, std::vector<int>& te,
                  std::vector<int>& tm) {
  te.assign(freqs.size(), 0);
  tm.assign(freqs.size(), 0);
  for (size_t d = 0; d < data.size(); ++d) {
    const Datum& one = data[d];
    const int f = nearest_frequency(freqs,one.freq_hz);
    if (f < 0) continue;
    if (one.q == Quantity::Log10RhoTe || one.q == Quantity::PhaseTe || one.q == Quantity::TipperRe ||
        one.q == Quantity::TipperIm) {
      te[static_cast<size_t>(f)] = 1;
    } else if (one.q == Quantity::Log10RhoTm || one.q == Quantity::PhaseTm) {
      tm[static_cast<size_t>(f)] = 1;
    }
  }
}
namespace fwd_internal {
std::size_t mt2d_wrapper_epoch=0;
struct Mt2dModule {
  void* handle = nullptr;
  std::string path;
};
Mt2dModule& mt2d_module() {
  static Mt2dModule module;
  return module;
}
void* open_mt2d(const std::string& path, std::string& error) {
  Mt2dModule& module = mt2d_module();
  if (module.handle != nullptr && module.path == path) return module.handle;
  if (module.handle != nullptr) {
    typedef void (*CloseFn)();
    CloseFn close = reinterpret_cast<CloseFn>(dlsym(module.handle, "mt2d_session_close"));
    if (close != nullptr) close();
    dlclose(module.handle);
    module.handle = nullptr;
    module.path.clear();
  }
  module.handle = dlopen(path.c_str(), RTLD_NOW);
  if (module.handle == nullptr) {
    error = dlerror() ? dlerror() : "failed to open forward shared library";
    return nullptr;
  }
  module.path = path;
  return module.handle;
}
int collect_geometric(const ForwardMesh& mesh, const ForwardRequest& request, std::vector<GeoHit>& hits,
                      std::vector<std::uint32_t>& counts, std::vector<float>& sig_e, std::string& error) {
  hits.clear();
  const int ntri = static_cast<int>(mesh.attr.size());
  counts.assign(static_cast<size_t>(ntri), 0);
  sig_e.assign(static_cast<size_t>(ntri), 0.f);
  const bool per_element = request.element_log10 != nullptr;
  const bool per_level = request.nlevel > 0;
  if (per_element && per_level) {
    error = "element-constant and level-set modes cannot be combined";
    return 1;
  }
  if (per_element && request.element_n != ntri) {
    error = "triangle resistivity count mismatch";
    return 1;
  }
  if (per_level && (request.level_phi == nullptr || request.phase_log10 == nullptr ||
                    (request.nlevel != 1 && request.nlevel != 2) || request.nphase != (1 << request.nlevel))) {
    error = "phase resistivity count mismatch";
    return 1;
  }
  if (!per_element && !per_level && !(request.background_rho > 0.0)) {
    error = "background resistivity must be positive";
    return 1;
  }
  if (!per_element && !per_level && (request.nblock < 0 || (request.nblock > 0 && request.blocks == nullptr))) {
    error = "no blocks provided";
    return 1;
  }
  if (mesh.y.size() != mesh.z.size()) {
    error = "mesh size mismatch";
    return 1;
  }
  std::vector<double> yr(mesh.y.size()), zr(mesh.z.size());
  for (size_t i = 0; i < mesh.y.size(); ++i) {
    yr[i] = std::strtod(sci(mesh.y[i]).c_str(), nullptr);
    zr[i] = std::strtod(sci(mesh.z[i]).c_str(), nullptr);
  }
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    if (id[0] < 0 || id[1] < 0 || id[2] < 0 || id[0] >= static_cast<int>(yr.size()) ||
        id[1] >= static_cast<int>(yr.size()) || id[2] >= static_cast<int>(yr.size())) {
      error = "triangle node index out of bounds";
      return 1;
    }
    const bool air = mesh.attr[static_cast<size_t>(t)] < 0;
    std::vector<CutSample> one;
    Lattice grid;
    const bool on_grid = request.lattice_grid && !air;
    if (on_grid) {
      if (request.nblock != request.lattice_ny * request.lattice_nz) {
        error = "lattice and block specification mismatch";
        return 1;
      }
      grid.y0 = request.lattice_y0;
      grid.y1 = request.lattice_y1;
      grid.z0 = request.lattice_z0;
      grid.z1 = request.lattice_z1;
      grid.ny = request.lattice_ny;
      grid.nz = request.lattice_nz;
      grid.background_rho = request.background_rho;
    }
    if (air) {
      if (!gauss_on_triangle(yr[static_cast<size_t>(id[0])], zr[static_cast<size_t>(id[0])],
                             yr[static_cast<size_t>(id[1])], zr[static_cast<size_t>(id[1])],
                             yr[static_cast<size_t>(id[2])], zr[static_cast<size_t>(id[2])], kAir, one, error))
        return 1;
    } else if (per_element || per_level) {
      if (!earth_piece_samples(mesh, request, t, one, error)) return 1;
    } else if (on_grid) {
      if (!cut_lattice_triangle(grid, request.blocks, yr[static_cast<size_t>(id[0])], zr[static_cast<size_t>(id[0])],
                                yr[static_cast<size_t>(id[1])], zr[static_cast<size_t>(id[1])],
                                yr[static_cast<size_t>(id[2])], zr[static_cast<size_t>(id[2])], one, error))
        return 1;
    } else if (!cut_triangle(yr[static_cast<size_t>(id[0])], zr[static_cast<size_t>(id[0])],
                             yr[static_cast<size_t>(id[1])], zr[static_cast<size_t>(id[1])],
                             yr[static_cast<size_t>(id[2])], zr[static_cast<size_t>(id[2])], request.blocks,
                             request.nblock, request.background_rho, one, error)) {
      return 1;
    }
    counts[static_cast<size_t>(t)] = static_cast<std::uint32_t>(one.size());
    double wsum = 0, acc = 0;
    for (size_t s = 0; s < one.size(); ++s) {
      GeoHit hit;
      hit.y = one[s].y;
      hit.z = one[s].z;
      hit.weight = one[s].weight;
      hit.sigma = one[s].sigma;
      int block = -1;
      if (!air && (per_element || per_level)) block = one[s].phase;
      else if (!air) {
        block = on_grid ? lattice_cell(grid, one[s].y, one[s].z)
                        : owning_block(one[s].y, one[s].z, request.blocks, request.nblock);
      }
      hit.block = block;
      hits.push_back(hit);
      wsum += one[s].weight;
      acc += one[s].weight * one[s].sigma;
    }
    sig_e[static_cast<size_t>(t)] =
        static_cast<float>(wsum > 0.0 ? acc / wsum : (air ? kAir : 1.0 / request.background_rho));
  }
  return 0;
}
int run_forward_impl(const ForwardMesh& mesh, const std::vector<double>& freqs, const ForwardRequest& request,
                std::vector<Prediction>& out, std::string& error, const double* draw, int nstat,
                std::vector<double>* dquad, std::vector<double>* dvert,
                int (*freq_draw)(int ifreq, int nstat, double* draw, void* user), void* freq_user, int nprobe,
                int (*freq_probe)(int ifreq, int iprobe, int nstat, double* draw, void* user),
                int (*probe_accum)(int ifreq, int iprobe, const double* dquad, int nquad, const double* dvert,
                                   int nvert, void* user),
                const int* mode_te, const int* mode_tm, bool keep_factors,
                const std::vector<int>* cell_quad, const std::vector<int>* cell_vertex,
                const RectCellQuadrature* cached_cut, const std::vector<int>* cached_orders,
                const std::vector<Q1Stencil>* q1_quad, const std::vector<Q1Stencil>* q1_vertex,
                const PSControlCache* ps_cache, SigmaMap* retained_material) {
  if(!valid_element_orders(mesh,request,error)||!q1_preflight(mesh,freqs,request,error)||!ps_control_preflight(mesh,freqs,request,error))return 1;
  PSControlCache local_ps;
  if(request.ps_control_model){if(!ps_cache){if(!prepare_ps_cache(mesh,*request.ps_control_model,local_ps,error))return 1;ps_cache=&local_ps;}if(!valid_ps_samples(*request.ps_control_model,*ps_cache,error))return 1;}
  std::vector<int> actual_orders;
  const bool cut=request.cell_cut_quadrature;
  if(cut && (!request.cell_model || request.forward_discretization!="hp3")){error="cut quadrature requires HP3 RectCells";return 1;}
  std::unique_ptr<RectCellQuadrature> local_cut;
  if(cut){
    // Reject malformed raw requests before advancing the retained-bank epoch.
    // The geometry packet deliberately does not validate mesh.rho: it is a
    // geometry-only API, so the forward wrapper owns the complete mesh contract.
    if(mesh.y.empty() || mesh.attr.empty() || mesh.y.size()!=mesh.z.size() || mesh.y.size()!=mesh.rho.size() || mesh.tri.size()%3 || mesh.attr.size()!=mesh.tri.size()/3 || mesh.y.size()>static_cast<size_t>(std::numeric_limits<int>::max()) || mesh.attr.size()>static_cast<size_t>(std::numeric_limits<int>::max())){error="invalid cut mesh array dimensions";return 1;}
    for(size_t v=0;v<mesh.y.size();++v)if(!std::isfinite(mesh.y[v])||!std::isfinite(mesh.z[v])){error="invalid cut mesh coordinates";return 1;}
    for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid cut triangle index";return 1;}
    for(size_t t=0;t<mesh.attr.size();++t){
      const int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];
      const long double by=static_cast<long double>(mesh.y[b])-mesh.y[a],bz=static_cast<long double>(mesh.z[b])-mesh.z[a],cy=static_cast<long double>(mesh.y[c])-mesh.y[a],cz=static_cast<long double>(mesh.z[c])-mesh.z[a];
      const long double area=by*cz-bz*cy;if(!std::isfinite(area)||area==0){error="invalid cut triangle area";return 1;}
    }
    if(freqs.empty() || mesh.station.empty() || !std::isfinite(request.side_sigma) || !(request.side_sigma>0) || !std::isfinite(request.side_depth_left) || !std::isfinite(request.side_depth_right)){error="invalid cut forward frequencies/stations/boundary";return 1;}
    for(double f:freqs)if(!std::isfinite(f)||!(f>0)){error="invalid cut frequency";return 1;}
    for(double rho:mesh.rho)if(!std::isfinite(rho)||!(rho>0)){error="invalid cut mesh resistivity";return 1;}
    for(int v:mesh.station){
      if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid cut station";return 1;}
      bool earth=false;for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0&&3*t+2<mesh.tri.size())for(int j=0;j<3;++j)earth=earth||mesh.tri[3*t+j]==v;
      if(!earth){error="cut station has no underground support";return 1;}
    }
    if(request.geometric_sigma||request.dp1_log10||request.element_log10||request.nlevel||request.lattice_grid){error="unsupported cut material request";return 1;}
    actual_orders=cached_orders?*cached_orders:(request.element_orders.empty()?fixed_hp3_cut_orders(mesh):request.element_orders);
    if(actual_orders.size()!=mesh.attr.size() || (!request.element_orders.empty()&&actual_orders!=request.element_orders)){error="cut cached orders do not match request";return 1;}
    try {if(!cached_cut){local_cut.reset(new RectCellQuadrature(build_rect_cell_quadrature(mesh,*request.cell_model,actual_orders)));cached_cut=local_cut.get();}}
    catch(const std::exception& ex){error=ex.what();return 1;}
    if(cached_cut->total_points()>static_cast<size_t>(std::numeric_limits<int>::max())){error="cut quadrature exceeds native integer capacity";return 1;}
    // Capability preflight must not switch the global module: switching closes
    // the current retained bank even when the new request is rejected.
    void* check=dlopen(request.lib_path.c_str(),RTLD_NOW|RTLD_LOCAL);if(!check){error="cannot inspect HP3 SIGQ3 library";return 1;}
    typedef int(*Capability)();auto cap=reinterpret_cast<Capability>(dlsym(check,"mt2d_hp3_adjoint_version"));
    const bool supported=cap&&cap()==2;dlclose(check);
    if(!supported){error="HP3 SIGQ3 capability unavailable";return 1;}
  }
  if(!request.cell_model)++mt2d_wrapper_epoch;
  const bool hp3=request.forward_discretization=="hp3";
  if(request.forward_discretization!="p2" && !hp3){error="forward_discretization must be p2 or hp3";return 1;}
  if(hp3 && (request.geometric_sigma || request.dp1_log10 || request.element_log10 || request.nlevel || request.lattice_grid)){
    error="hp3 supports nodal PS material only";return 1;
  }
  if(request.cell_model){
    if(!hp3){error="rectangular-cell material requires hp3";return 1;}
    try{request.cell_model->validate();}catch(const std::exception&ex){error=ex.what();return 1;}
    for(double m:request.cell_model->log10_rho)if(!cell_material_representable(m)){
      error="invalid rectangular-cell conductivity";return 1;
    }
    if(!cell_material_representable(request.cell_model->background_log10)){error="unrepresentable rectangular-cell background material";return 1;}
    ++mt2d_wrapper_epoch;
  }
  const auto cell_value=[&](int k){const auto&c=*request.cell_model;return k<0?c.background_log10:c.log10_rho[k];};
  const auto cell_log=[&](double y,double z){return cell_value(request.cell_model->cell_at(y,z));};
  const int nq=hp3?100:25;
  const double material_air=hp3?1e-12:kAir;
  out.clear();
  error.clear();
  if (freqs.empty()) {
    error = "no frequencies provided";
    return 1;
  }
  if (mesh.y.size() != mesh.z.size() || mesh.y.size() != mesh.rho.size() || mesh.tri.size() % 3 != 0 ||
      mesh.attr.size() != mesh.tri.size() / 3) {
    error = "mesh size mismatch";
    return 1;
  }
  const int n = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  int n_earth = 0;
  for (int t = 0; t < ntri; ++t)
    if (mesh.attr[static_cast<size_t>(t)] >= 0) ++n_earth;
  if (request.dp1_log10 != nullptr) {
    if (request.geometric_sigma) {
      error = "DP1 does not support cut-cell meshes";
      return 1;
    }
    if (request.element_log10 != nullptr || request.nlevel > 0) {
      error = "DP1 cannot be combined with other conductivity modes";
      return 1;
    }
    if (request.dp1_n != 3 * n_earth) {
      error = "DP1 unknown count mismatch";
      return 1;
    }
    for (int i = 0; i < request.dp1_n; ++i) {
      if (!std::isfinite(request.dp1_log10[i])) {
        error = "DP1 coefficient is non-finite";
        return 1;
      }
    }
  }
  int nquad_written = cut?static_cast<int>(cached_cut->total_points()):ntri*nq;
  const std::string mesh_hash=cut?cut_mesh_hash(mesh):"",model_hash=cut?cut_model_hash(*request.cell_model):"";
  std::vector<double> yr(static_cast<size_t>(n)), zr(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    yr[static_cast<size_t>(i)] = std::strtod(sci(mesh.y[static_cast<size_t>(i)], hp3).c_str(), nullptr);
    zr[static_cast<size_t>(i)] = std::strtod(sci(mesh.z[static_cast<size_t>(i)], hp3).c_str(), nullptr);
    if (!(mesh.rho[static_cast<size_t>(i)] > 0.0)) {
      error = "resistivity must be positive";
      return 1;
    }
  }
  std::vector<int> used(static_cast<size_t>(n), 0), remap(static_cast<size_t>(n), -1);
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      const int id = mesh.tri[static_cast<size_t>(3 * t + k)];
      if (id < 0 || id >= n) {
        error = "triangle node index out of bounds";
        return 1;
      }
      used[static_cast<size_t>(id)] = 1;
    }
  }
  int ne = 0;
  for (int i = 0; i < n; ++i)
    if (used[static_cast<size_t>(i)]) remap[static_cast<size_t>(i)] = ne++;
  Mesh earth;
  std::vector<double> m(static_cast<size_t>(ne));
  earth.y.resize(static_cast<size_t>(ne));
  earth.z.resize(static_cast<size_t>(ne));
  for (int i = 0; i < n; ++i) {
    const int r = remap[static_cast<size_t>(i)];
    if (r < 0) continue;
    earth.y[static_cast<size_t>(r)] = yr[static_cast<size_t>(i)];
    earth.z[static_cast<size_t>(r)] = zr[static_cast<size_t>(i)];
    m[static_cast<size_t>(r)] = std::log10(mesh.rho[static_cast<size_t>(i)]);
  }
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k) earth.tri.push_back(remap[static_cast<size_t>(mesh.tri[static_cast<size_t>(3 * t + k)])]);
  }
  std::vector<double> gy, gz;
  std::unique_ptr<Field> field;
  if (!request.ps_control_model && !request.cell_model && !request.q1_model && !request.geometric_sigma && request.dp1_log10 == nullptr) {
    vertex_gradients(earth, m, gy, gz);
    field.reset(new Field(earth, m, gy, gz));
  }
  const std::string work = absolute_path(request.work_dir);
  const std::string base = work + "/mesh";
  {
    std::ofstream node(base + ".node");
    node << n << " 2 0 1\n";
    for (int i = 0; i < n; ++i) {
      int marker = 0;
      for (size_t s = 0; s < mesh.station.size(); ++s)
        if (mesh.station[s] == i) marker = 99;
      node << i << " " << sci(yr[static_cast<size_t>(i)], hp3) << " " << sci(zr[static_cast<size_t>(i)], hp3) << " " << marker
           << "\n";
    }
    std::ofstream ele(base + ".ele");
    ele << ntri << " 3 1\n";
    for (int t = 0; t < ntri; ++t) {
      ele << t << " " << mesh.tri[static_cast<size_t>(3 * t)] << " " << mesh.tri[static_cast<size_t>(3 * t + 1)] << " "
          << mesh.tri[static_cast<size_t>(3 * t + 2)] << " " << mesh.attr[static_cast<size_t>(t)] << "\n";
    }
    std::map<std::pair<int, int>, std::vector<int>> edge_slot;
    std::vector<int> neigh(static_cast<size_t>(ntri * 3), -1);
    for (int t = 0; t < ntri; ++t) {
      const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                         mesh.tri[static_cast<size_t>(3 * t + 2)]};
      const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
      for (int e = 0; e < 3; ++e) {
        int a = id[opp[e][0]];
        int b = id[opp[e][1]];
        if (a > b) std::swap(a, b);
        edge_slot[std::make_pair(a, b)].push_back(t * 3 + e);
      }
    }
    std::ofstream nei(base + ".neigh");
    nei << ntri << " 3\n";
    std::ofstream edge(base + ".edge");
    edge << edge_slot.size() << " 1\n";
    int eid = 0;
    for (std::map<std::pair<int, int>, std::vector<int>>::const_iterator it = edge_slot.begin();
         it != edge_slot.end(); ++it) {
      const int mark = it->second.size() == 1 ? 1 : 0;
      edge << eid++ << " " << it->first.first << " " << it->first.second << " " << mark << "\n";
      if (it->second.size() == 2) {
        const int s0 = it->second[0];
        const int s1 = it->second[1];
        neigh[static_cast<size_t>(s0)] = s1 / 3;
        neigh[static_cast<size_t>(s1)] = s0 / 3;
      }
    }
    for (int t = 0; t < ntri; ++t) {
      nei << t << " " << neigh[static_cast<size_t>(3 * t)] << " " << neigh[static_cast<size_t>(3 * t + 1)] << " "
          << neigh[static_cast<size_t>(3 * t + 2)] << "\n";
    }
    if(hp3){
      if(mesh.station.empty()){error="hp3 needs stations";return 1;}
      std::vector<int> high(ntri,0);
      for(int station:mesh.station){
        if(station<0 || station>=n || remap[station]<0){error="invalid hp3 station";return 1;}
        for(int t=0;t<ntri;++t)for(int j=0;j<3;++j)if(mesh.tri[3*t+j]==station)high[t]=1;
      }
      std::vector<int> counts;
      counts.push_back(std::count(high.begin(),high.end(),1));
      for(int ring=0;ring<2;++ring){auto next=high;for(int t=0;t<ntri;++t)if(high[t])for(int j=0;j<3;++j)if(neigh[3*t+j]>=0)next[neigh[3*t+j]]=1;high.swap(next);counts.push_back(std::count(high.begin(),high.end(),1));}
      if(actual_orders.empty()){actual_orders.resize(ntri);for(int t=0;t<ntri;++t)actual_orders[t]=request.element_orders.empty()?(high[t]?4:2):request.element_orders[t];}
      // One resolved map controls the written basis and the cut integration.
      std::ofstream orders(base+".orders");orders<<ntri<<"\n";for(int order:actual_orders)orders<<order<<"\n";
      std::ofstream selection(base+".hp3_selection");
      if(request.element_orders.empty())selection<<"station-star-plus-two-edge-rings-v1 3 "<<counts[0]<<" "<<counts[1]<<" "<<counts[2]<<"\n";
      else selection<<"research-explicit-orders-v1 "<<order_hash(actual_orders)<<" "<<std::count(actual_orders.begin(),actual_orders.end(),2)<<" "<<std::count(actual_orders.begin(),actual_orders.end(),4)<<"\n";
      std::vector<double> station(n,0.),edge_sigma(ntri*3,material_air);
      for(int id:mesh.station)station[id]=request.ps_control_model?std::pow(10.,-ps_row_value(request.ps_control_model->basis,ps_cache->vparent[id],ps_cache->vw.data()+9*id,request.ps_control_model->log10_rho)):request.q1_model?std::pow(10.,-(q1_vertex?q1_stencil_value((*q1_vertex)[id],request.q1_model->log10_rho,request.q1_model->bg_log10_rho):request.q1_model->value_at(yr[id],zr[id]))):request.cell_model?std::pow(10.,-(cell_vertex?cell_value((*cell_vertex)[id]):cell_log(yr[id],zr[id]))):1./mesh.rho[id];
      int et=0;
      for(int t=0;t<ntri;++t){
        if(mesh.attr[t]<0)continue;
        double cy=0,cz=0;for(int j=0;j<3;++j){cy+=yr[mesh.tri[3*t+j]]/3.;cz+=zr[mesh.tri[3*t+j]]/3.;}
        for(int j=0;j<3;++j){int u=mesh.tri[3*t+(j+1)%3],v=mesh.tri[3*t+(j+2)%3];double y=.5*(yr[u]+yr[v]),z=.5*(zr[u]+zr[v]);
          double coord_scale=1.;for(int k=0;k<3;++k){int vtx=mesh.tri[3*t+k];coord_scale=std::max(coord_scale,std::max(std::abs(yr[vtx]),std::abs(zr[vtx])));}
          const double eta=std::max(1e-6,64*std::numeric_limits<double>::epsilon()*coord_scale/std::max(1e-300,std::hypot(cy-y,cz-z)));
          if(eta>1e-3){error="hp3 edge material coordinate resolution insufficient";return 1;}
          y+=eta*(cy-y);z+=eta*(cz-z);double mv=0;if(request.ps_control_model)mv=ps_row_value(request.ps_control_model->basis,ps_cache->eparent[3*t+j],ps_cache->ew.data()+9*(3*t+j),request.ps_control_model->log10_rho);else if(request.q1_model)mv=request.q1_model->value_at(y,z);else if(request.cell_model)mv=cell_log(y,z);else if(!field->value_in_triangle(et,y,z,mv)){error="hp3 edge material failed";return 1;}edge_sigma[3*t+j]=std::pow(10.,-mv);}
        ++et;
      }
      std::ofstream acc(base+".accuracy_sigma.bin",std::ios::binary);acc.write("SACC",4);write_u32(acc,2);write_u32(acc,n);write_u32(acc,ntri);acc.write(reinterpret_cast<const char*>(station.data()),station.size()*sizeof(double));acc.write(reinterpret_cast<const char*>(edge_sigma.data()),edge_sigma.size()*sizeof(double));
    }
    if(!hp3)std::remove((base+".accuracy_sigma.bin").c_str());
    std::vector<float> sig_e(static_cast<size_t>(ntri));
    std::ofstream quad(base + ".sigma_quad.bin", std::ios::binary);
    quad.write("SIGQ", 4);
    std::vector<GeoHit> hits;
    if(cut){
      const auto& p=*cached_cut;const std::uint64_t total=p.total_points();
      std::vector<double>sig(total),xz(2*total);
      for(int t=0;t<ntri;++t){double mean=0;for(std::uint64_t k=p.offsets[t];k<p.offsets[t+1];++k){sig[k]=mesh.attr[t]<0?material_air:std::pow(10.,-cell_value(p.cell[k]));xz[2*k]=p.y[k];xz[2*k+1]=p.z[k];mean+=p.weights[k]*sig[k];}sig_e[t]=static_cast<float>(mean);}
      write_u32(quad,3);write_u32(quad,ntri);write_u32(quad,0);quad.write(reinterpret_cast<const char*>(&total),8);
      quad.write(reinterpret_cast<const char*>(p.offsets.data()),p.offsets.size()*8);quad.write(model_hash.data(),64);quad.write(mesh_hash.data(),64);
      for(const std::vector<double>* a:std::array<const std::vector<double>*,4>{{&p.bary,&p.weights,&sig,&xz}})quad.write(reinterpret_cast<const char*>(a->data()),a->size()*sizeof(double));
      if(!quad){error="cannot write cut SIGQ3 packet";return 1;}
    } else if (request.geometric_sigma) {
      std::vector<std::uint32_t> counts;
      if (collect_geometric(mesh, request, hits, counts, sig_e, error) != 0) return 1;
      nquad_written = static_cast<int>(hits.size());
      std::vector<double> sig(hits.size()), weight(hits.size()), xz(hits.size() * 2);
      for (size_t s = 0; s < hits.size(); ++s) {
        sig[s] = hits[s].sigma;
        weight[s] = hits[s].weight;
        xz[2 * s] = hits[s].y;
        xz[2 * s + 1] = hits[s].z;
      }
      write_u32(quad, 2);
      write_u32(quad, static_cast<std::uint32_t>(ntri));
      write_u32(quad, static_cast<std::uint32_t>(hits.size()));
      for (int t = 0; t < ntri; ++t) write_u32(quad, counts[static_cast<size_t>(t)]);
      quad.write(reinterpret_cast<const char*>(sig.data()), static_cast<std::streamsize>(sig.size() * sizeof(double)));
      quad.write(reinterpret_cast<const char*>(weight.data()),
                 static_cast<std::streamsize>(weight.size() * sizeof(double)));
      quad.write(reinterpret_cast<const char*>(xz.data()), static_cast<std::streamsize>(xz.size() * sizeof(double)));
    } else {
      std::vector<double> sig(static_cast<size_t>(ntri) * nq), xz(static_cast<size_t>(ntri) * nq * 2);
      int earth_tri = 0;
      for (int t = 0; t < ntri; ++t) {
        const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                           mesh.tri[static_cast<size_t>(3 * t + 2)]};
        const bool air = mesh.attr[static_cast<size_t>(t)] < 0;
        double acc = 0;
        for (int q = 0; q < nq; ++q) {
          double y, z;
          material_point(yr[static_cast<size_t>(id[0])], zr[static_cast<size_t>(id[0])], yr[static_cast<size_t>(id[1])],
                     zr[static_cast<size_t>(id[1])], yr[static_cast<size_t>(id[2])], zr[static_cast<size_t>(id[2])], q,
                     hp3, y, z);
          double sigq = material_air;
          if (!air) {
            double mv = 0;
            if(request.ps_control_model){size_t row=ps_cache->qbase[t]+q;mv=ps_row_value(request.ps_control_model->basis,ps_cache->qparent[row],ps_cache->qw.data()+9*row,request.ps_control_model->log10_rho);
            }else if(request.q1_model){mv=q1_quad?q1_stencil_value((*q1_quad)[static_cast<size_t>(t)*nq+q],request.q1_model->log10_rho,request.q1_model->bg_log10_rho):request.q1_model->value_at(y,z);
            }else if(request.cell_model){mv=cell_quad?cell_value((*cell_quad)[static_cast<size_t>(t)*nq+q]):cell_log(y,z);
            } else if (request.dp1_log10 != nullptr) {
              double l0 = 0, l1 = 0, l2 = 0;
              dp1_barycentric(q, l0, l1, l2);
              const double* mm = request.dp1_log10 + 3 * earth_tri;
              mv = l0 * mm[0] + l1 * mm[1] + l2 * mm[2];
            } else if (!field->value_in_triangle(earth_tri, y, z, mv) && !field->value_at(y, z, mv)) {
              error = "quadrature point outside interpolation triangle";
              return 1;
            }
            sigq = std::pow(10.0, -mv);
          }
          const size_t k = static_cast<size_t>(t) * nq + static_cast<size_t>(q);
          sig[k] = sigq;
          xz[2 * k] = y;
          xz[2 * k + 1] = z;
          acc += sigq;
        }
        sig_e[static_cast<size_t>(t)] = static_cast<float>(air ? material_air : acc / nq);
        if (!air) ++earth_tri;
      }
      write_u32(quad, hp3 ? 2 : 1);
      write_u32(quad, static_cast<std::uint32_t>(ntri));
      write_u32(quad, nq);
      if(hp3){
        std::vector<double> bary(300),weights(100);
        for(int q=0;q<100;++q)hp3_rule(q,bary[3*q],bary[3*q+1],bary[3*q+2],&weights[q]);
        quad.write(reinterpret_cast<const char*>(bary.data()),bary.size()*sizeof(double));
        quad.write(reinterpret_cast<const char*>(weights.data()),weights.size()*sizeof(double));
      }
      quad.write(reinterpret_cast<const char*>(sig.data()), static_cast<std::streamsize>(sig.size() * sizeof(double)));
      quad.write(reinterpret_cast<const char*>(xz.data()), static_cast<std::streamsize>(xz.size() * sizeof(double)));
      if (retained_material) retained_material->sigma_quad = std::move(sig);
    }
    if(hp3){
      // Replay contract: this packet supports these per-parent FE orders only.
      // Promoting P2->P4 requires regeneration; editing .orders alone is invalid.
      std::ofstream rule(base+".sigma_quad.rule.json");
      rule<<"{\n  \"schema\": 1,\n  \"operator_policy\": \""<<(request.element_orders.empty()?"fixed-hp3":"research-explicit")<<"\",\n  \"research_override\": "<<(request.element_orders.empty()?"false":"true")<<",\n  \"sigq_version\": "<<(cut?3:2)<<",\n  \"ntri\": "<<ntri<<",\n  \"total_points\": "<<nquad_written<<",\n  \"order_sha256\": \""<<order_hash(actual_orders)<<"\",\n  \"mesh_sha256\": \""<<(cut?mesh_hash:cut_mesh_hash(mesh))<<"\",\n  \"p2_count\": "<<std::count(actual_orders.begin(),actual_orders.end(),2)<<",\n  \"p4_count\": "<<std::count(actual_orders.begin(),actual_orders.end(),4)<<",\n  \"orders\": [";
      for(size_t t=0;t<actual_orders.size();++t){if(t)rule<<",";rule<<actual_orders[t];}
      rule<<"],\n  \"model_sha256\": ";if(cut)rule<<"\""<<model_hash<<"\"";else rule<<"null";
      rule<<",\n  \"rule_points_per_subtriangle\": [";for(size_t t=0;t<actual_orders.size();++t){if(t)rule<<",";rule<<(cut?(actual_orders[t]==2?9:25):25);}
      rule<<"],\n  \"exact_polynomial_degree\": [";for(size_t t=0;t<actual_orders.size();++t){if(t)rule<<",";rule<<(cut?2*actual_orders[t]:8);}
      rule<<"]";
      if(request.ps_control_model)rule<<",\n  \"material_parameterization\": \"ps-control-log10\",\n  \"research_material\": true";
      if(request.q1_model)rule<<",\n  \"material_parameterization\": \"rect-q1-log10\",\n  \"research_material\": true";
      rule<<",\n  \"requires_packet_regeneration_on_order_change\": true\n}\n";
      if(!rule){error="cannot write quadrature rule metadata";return 1;}
    }else std::remove((base+".sigma_quad.rule.json").c_str());
    std::vector<int> dp1_owner, dp1_loc;
    if (request.dp1_log10 != nullptr && !dp1_owners(mesh.tri, mesh.attr, n, dp1_owner, dp1_loc, error)) return 1;
    std::vector<float> sig_v(static_cast<size_t>(n), static_cast<float>(material_air));
    for (int i = 0; i < n; ++i) {
      if (remap[static_cast<size_t>(i)] < 0) continue;
      if(request.ps_control_model){sig_v[i]=static_cast<float>(std::pow(10.,-ps_row_value(request.ps_control_model->basis,ps_cache->vparent[i],ps_cache->vw.data()+9*i,request.ps_control_model->log10_rho)));
      }else if(request.q1_model){sig_v[i]=static_cast<float>(std::pow(10.,-(q1_vertex?q1_stencil_value((*q1_vertex)[i],request.q1_model->log10_rho,request.q1_model->bg_log10_rho):request.q1_model->value_at(yr[i],zr[i]))));
      }else if(request.cell_model){sig_v[i]=static_cast<float>(std::pow(10.,-(cell_vertex?cell_value((*cell_vertex)[i]):cell_log(yr[i],zr[i]))));
      } else if (request.dp1_log10 != nullptr) {
        const int e = dp1_owner[static_cast<size_t>(i)];
        const int k = dp1_loc[static_cast<size_t>(i)];
        if (e >= 0 && k >= 0) {
          sig_v[static_cast<size_t>(i)] =
              static_cast<float>(std::pow(10.0, -request.dp1_log10[static_cast<size_t>(3 * e + k)]));
        }
      } else if (request.element_log10 != nullptr || request.nlevel > 0) {
        const VertexSigma owner = vertex_sigma_of(mesh, request, i);
        sig_v[static_cast<size_t>(i)] = static_cast<float>(owner.sigma > 0.0 ? owner.sigma : kAir);
      } else if (request.geometric_sigma) {
        sig_v[static_cast<size_t>(i)] = static_cast<float>(
            block_sigma(yr[static_cast<size_t>(i)], zr[static_cast<size_t>(i)], request.blocks, request.nblock,
                        request.background_rho));
      } else {
        sig_v[static_cast<size_t>(i)] = static_cast<float>(1.0 / mesh.rho[static_cast<size_t>(i)]);
      }
    }
    std::ofstream vb(base + ".sigma_vertex.bin", std::ios::binary);
    vb.write("SIGV", 4);
    write_u32(vb, 1);
    write_u32(vb, static_cast<std::uint32_t>(n));
    vb.write(reinterpret_cast<const char*>(sig_v.data()), static_cast<std::streamsize>(sig_v.size() * sizeof(float)));
    std::ofstream eb(base + ".sigma_element.bin", std::ios::binary);
    eb.write("SIGE", 4);
    write_u32(eb, 1);
    write_u32(eb, static_cast<std::uint32_t>(ntri));
    eb.write(reinterpret_cast<const char*>(sig_e.data()), static_cast<std::streamsize>(sig_e.size() * sizeof(float)));
    std::ofstream cfg(base + ".config");
    cfg << "mesh\n" << sci(freqs[0]) << "\n0.0\n0\n99\n2\n";
    cfg << sci(kAir) << " 1 1 0\n";
    cfg << sci(request.side_sigma) << " 1 1 1e20\n";
    cfg << "2\n-1 " << sci(kAir) << " 1 1\n1 " << sci(request.side_sigma) << " 1 1\n";
  }
  // Share the actual SIGQ2 samples and PS geometry with the derivative bank.
  // Each native session owns an immutable mesh. Only its gradient stencil
  // survives a material update. The field and conductivity belong to this call.
  if (retained_material) {
    retained_material->earth = std::move(earth);
    retained_material->remap = std::move(remap);
    retained_material->m = std::move(m);
    retained_material->field = std::move(field);
    if (retained_material->jac.empty())
      gradient_jacobian(retained_material->earth, retained_material->jac);
  }
  const std::string out_dir = work + "/out";
  if (mkdir(out_dir.c_str(), 0755) != 0 && errno != EEXIST) {
    error = "failed to create output directory";
    return 1;
  }
  if(hp3)for(size_t f=0;f<freqs.size();++f){
    std::string dir=out_dir;if(freqs.size()>1){char sub[32];std::snprintf(sub,sizeof(sub),"/f%03zu",f);dir+=sub;}
    std::remove((dir+"/2dmt_discretization").c_str());std::remove((dir+"/2dmt_solver_execution.json").c_str());
    std::remove((dir+"/2dmt_tipper").c_str());
  }
  void* lib = open_mt2d(request.lib_path, error);
  if (!lib) return 1;
  if(hp3){typedef int(*Capability)();auto cap=reinterpret_cast<Capability>(dlsym(lib,"mt2d_hp3_adjoint_version"));if(!cap || (cap()!=1 && cap()!=2) || (cut && cap()!=2)){error="HP3 adjoint capability unavailable";return 1;}}

  typedef int (*RunFreqs)(const char*, const double*, int);
  RunFreqs run = reinterpret_cast<RunFreqs>(dlsym(lib, "mt2d_run_freqs"));
  if (!run) {
    error = "forward library missing mt2d_run_freqs";
    return 1;
  }
  int rc = 1;
  bool missing_hook = false;
  {
    EnvGuard env(work);
    char side[64];
    std::snprintf(side, sizeof(side), "%.16g", request.side_sigma);
    char dl[64], dr[64];
    std::snprintf(dl, sizeof(dl), "%.16g", request.side_depth_left);
    std::snprintf(dr, sizeof(dr), "%.16g", request.side_depth_right);
    typedef int (*SolverAvail)(const char*);
    SolverAvail avail = reinterpret_cast<SolverAvail>(dlsym(lib, "mt2d_solver_available"));
    if (!avail || !avail("pardiso")) {
      error = "forward library missing PARDISO support";
      return 1;
    }
    env.set("MT2D_SOLVER", "pardiso");
    if(cut){env.set("MT2D_SIGQ3_MODEL_SHA256",model_hash);env.set("MT2D_SIGQ3_MESH_SHA256",mesh_hash);}
    env.set("MT2D_SIGMA_GP", "0");
    env.set("MT2D_VERTEX_SIGMA", "1");
    env.set("MT2D_PY_SIDE", "1");
    env.set("MT2D_PY_POST", "1");
    env.set("MT2D_DUMP_FIELDS", "0");
    env.set("MT2D_PROFILE", "0");
    env.set("MT2D_QUASI_STATIC", "1");
    env.set("MT2D_ORDER", hp3?"4":"2");
    if(!hp3)env.set("MT2D_HP24_ORDERS", "");
    if(hp3){env.set("MT2D_HP24_ORDERS",base+".orders");env.set("MT2D_PARDISO_MODE","c6");env.set("MT2D_PARDISO_FACTORS","2");env.set("MT2D_QUAD_SIGMA","1");env.set("MT2D_P2_EXTRACT","grad");env.set("MT2D_ACCURACY_DIAGNOSTICS","0");env.set("MT2D_ACCURACY_VERTICAL_EDGE","0");env.set("MT2D_ACCURACY_CONSISTENT_FLUX","0");env.set("MT2D_AIR_DTN","0");env.set("MT2D_HANGING_FILE","");}

    std::string threads = "1";
    if (const char* th = std::getenv("INV2D_THREADS")) {
      char* end = nullptr;
      const long n = std::strtol(th, &end, 10);
      if (end != th && end != nullptr && *end == '\0' && n > 0) threads = th;
    }
    env.set("OMP_NUM_THREADS", threads);
    env.set("OPENBLAS_NUM_THREADS", threads);
    env.set("MKL_NUM_THREADS", threads);
    env.set("VECLIB_MAXIMUM_THREADS", threads);
    env.set("MT2D_SIDE_SIG", side);
    env.set("MT2D_SIDE_DL", request.side_depth_left != 0.0 ? std::string(dl) : std::string());
    env.set("MT2D_SIDE_DR", request.side_depth_right != 0.0 ? std::string(dr) : std::string());
    env.set("MT2D_OUT_DIR", out_dir);
    env.set("BMT_SIGMA_LINEAR_CONTRAST", "0");
    typedef void (*SetMask)(const int*, const int*, int);
    SetMask set_mask = reinterpret_cast<SetMask>(dlsym(lib, "mt2d_set_mode_mask"));
    const int nfreq_mask = static_cast<int>(freqs.size());
    bool want_skip = false;
    if (mode_te != nullptr && mode_tm != nullptr) {
      for (int i = 0; i < nfreq_mask; ++i) {
        if (mode_te[i] == 0 || mode_tm[i] == 0) want_skip = true;
      }
    }
    if (want_skip && set_mask == nullptr) {
      error = "forward library does not support mode skipping";
      return 1;
    }
    if (set_mask != nullptr) {
      if (mode_te != nullptr && mode_tm != nullptr) set_mask(mode_te, mode_tm, nfreq_mask);
      else set_mask(nullptr, nullptr, 0);
    }
    {
      typedef void (*SetLevel)(int, const int*, const double*, const double*, double*, double*);
      SetLevel set_level = reinterpret_cast<SetLevel>(dlsym(lib, "mt2d_set_level_samples"));
      if (request.level_npoint > 0) {
        if (set_level == nullptr || request.level_elem == nullptr || request.level_l0 == nullptr ||
            request.level_l1 == nullptr || request.level_gte == nullptr || request.level_gtm == nullptr) {
          error = "forward library missing level-set interface derivative API";
          return 1;
        }
        set_level(request.level_npoint, request.level_elem, request.level_l0, request.level_l1, request.level_gte,
                  request.level_gtm);
      } else if (set_level != nullptr) {
        set_level(0, nullptr, nullptr, nullptr, nullptr, nullptr);
      }
    }
    typedef void (*SetKeep)(int);
    SetKeep set_keep = reinterpret_cast<SetKeep>(dlsym(lib, "mt2d_set_keep_factors"));
    if (keep_factors && set_keep == nullptr) {
      error = "forward library does not support factor retention";
      return 1;
    }
    if (set_keep != nullptr) set_keep(keep_factors ? 1 : 0);
    if (freq_draw != nullptr) {
      typedef void (*SetFreq)(int (*)(int, int, double*, void*), void*);
      typedef void (*SetProbe)(int, int (*)(int, int, int, double*, void*),
                               int (*)(int, int, const double*, int, const double*, int, void*), void*);
      SetFreq set = reinterpret_cast<SetFreq>(dlsym(lib, "mt2d_set_freq_draw"));
      SetProbe set_probe = reinterpret_cast<SetProbe>(dlsym(lib, "mt2d_set_freq_probes"));
      if (!set) {
        missing_hook = true;
      } else if (nprobe > 0 && (freq_probe == nullptr || probe_accum == nullptr || !set_probe)) {
        error = "forward library missing curvature probe API";
        rc = 1;
      } else {
        set(freq_draw, freq_user);
        if (nprobe > 0) set_probe(nprobe, freq_probe, probe_accum, freq_user);
        rc = run("mesh.config", freqs.data(), static_cast<int>(freqs.size()));
        if (nprobe > 0 && set_probe) set_probe(0, nullptr, nullptr, nullptr);
        set(nullptr, nullptr);
      }
    } else if (draw != nullptr) {
      typedef int (*SetDeriv)(const double*, int, int);
      SetDeriv set = reinterpret_cast<SetDeriv>(dlsym(lib, "mt2d_set_output_deriv"));
      if (!set || set(draw, static_cast<int>(freqs.size()), nstat) != 0) {
        error = "forward library does not accept data misfit derivatives";
        rc = 1;
      } else {
        rc = run("mesh.config", freqs.data(), static_cast<int>(freqs.size()));
      }
    } else {
      rc = run("mesh.config", freqs.data(), static_cast<int>(freqs.size()));
    }
    if (set_mask != nullptr) set_mask(nullptr, nullptr, 0);
  }
  if (rc == 0 && (dquad != nullptr || dvert != nullptr)) {
    typedef int (*TakeDeriv)(double*, int, double*, int);
    TakeDeriv take = reinterpret_cast<TakeDeriv>(dlsym(lib, "mt2d_take_sigma_deriv"));
    if (dquad == nullptr || dvert == nullptr || !take) {
      error = "conductivity derivative not available";
      rc = 2;
    } else {
      dquad->assign(static_cast<size_t>(nquad_written), 0.0);
      dvert->assign(static_cast<size_t>(n), 0.0);
      rc = take(dquad->data(), static_cast<int>(dquad->size()), dvert->data(), n);
      if (rc != 0) error = "conductivity derivative not available";
    }
  }
  if (missing_hook) {
    error = "forward library missing per-frequency adjoint API";
    return 9;
  }
  if (rc != 0) {
    error = error.empty() ? "forward solve failed" : error;
    return rc;
  }
  for (size_t f = 0; f < freqs.size(); ++f) {
    std::string dir = out_dir;
    if (freqs.size() > 1) {
      char sub[16];
      std::snprintf(sub, sizeof(sub), "/f%03zu", f);
      dir += sub;
    }
    if(hp3){
      std::ifstream orders(base+".orders");int nt=0,n2=0,n4=0,ord=0;orders>>nt;for(int t=0;t<nt;++t){orders>>ord;if(ord==2)++n2;else if(ord==4)++n4;}
      std::ifstream disc(dir+"/2dmt_discretization");int actual=0,ndof=0,p2=0,p4=0;disc>>actual>>ndof>>p2>>p4;
      std::ifstream evidence(dir+"/2dmt_solver_execution.json");std::string json((std::istreambuf_iterator<char>(evidence)),std::istreambuf_iterator<char>());
      double schema=0,frequency=0,mtype=0,factors=0,status=0;
      if(!disc || actual!=24 || ndof<6 || p2!=n2 || p4!=n4 || n2+n4!=ntri ||
         !execution_number(json,"schema",schema) || schema!=1 || !execution_number(json,"frequency",frequency) || std::abs(frequency-freqs[f])>1e-12*std::abs(freqs[f]) ||
         !execution_number(json,"mtype",mtype) || mtype!=6 || !execution_number(json,"factors",factors) ||
         !(factors==2*freqs.size() || (!keep_factors && factors==2)) ||
         !execution_number(json,"error",status) || status!=0 ||
         !std::regex_search(json,std::regex(R"("pardiso_executed"\s*:\s*true)"))){
        error="HP3 requires actual order24 selection and C6 dual-factor execution evidence";return 1;
      }
    }
    std::vector<Prediction> rows;
    if (load_station_file(dir, freqs[f], rows, error, hp3) != 0) return 1;
    out.insert(out.end(), rows.begin(), rows.end());
  }
  return 0;
}

}  // namespace fwd_internal

using namespace fwd_internal;

int run_forward(const ForwardMesh& mesh, const std::vector<double>& freqs, const ForwardRequest& request,
                std::vector<Prediction>& out, std::string& error, const double* draw, int nstat,
                std::vector<double>* dquad, std::vector<double>* dvert,
                int (*freq_draw)(int,int,double*,void*), void* freq_user, int nprobe,
                int (*freq_probe)(int,int,int,double*,void*),
                int (*probe_accum)(int,int,const double*,int,const double*,int,void*),
                const int* mode_te, const int* mode_tm, bool keep_factors) {
  return run_forward_impl(mesh,freqs,request,out,error,draw,nstat,dquad,dvert,freq_draw,freq_user,nprobe,
                          freq_probe,probe_accum,mode_te,mode_tm,keep_factors,nullptr,nullptr);
}

std::vector<double> frequencies_of(const std::vector<Datum>& data) {
  std::vector<double> frequencies;
  frequencies.reserve(data.size());
  for (const Datum& row:data) frequencies.push_back(row.freq_hz);
  std::sort(frequencies.begin(),frequencies.end());
  frequencies.erase(std::unique(frequencies.begin(),frequencies.end()),frequencies.end());
  return frequencies;
}

const Prediction* match_prediction(const std::vector<Prediction>& predicted, double x_m, double freq_hz) {
  const Prediction* best = nullptr;
  double best_df = 1.e-6, best_dy = 1.;
  for (const Prediction& row:predicted) {
    const double df=frequency_distance(row.freq_hz,freq_hz);
    const double dy=std::abs(row.y_m-x_m);
    if (df<=best_df && dy<=1. && (!best || df<best_df || dy<best_dy)) {
      best=&row;
      best_df=df;
      best_dy=dy;
    }
  }
  return best;
}

int data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                  const ForwardRequest& request, double rho_min, double rho_max, std::vector<double>& dphi_dy,
                  double& phi, std::string& error, std::vector<Prediction>* predictions, bool with_gradient,
                  int nprobe, std::vector<double>* node_diag, bool keep_factors, const std::vector<double>* y_mesh,
                  std::vector<std::vector<double>>* node_probes, std::vector<double>* raw_log10_gradient,
                  std::vector<std::vector<double>>* raw_node_probes) {
  if((request.cell_model||request.q1_model||request.ps_control_model) && with_gradient){error="independent material gradients require the corresponding HP3 material session";return 1;}
  if(request.forward_discretization=="hp3")for(const auto& datum:data)if(datum.q==Quantity::TipperRe || datum.q==Quantity::TipperIm){error="HP3 tipper is not supported";return 1;}
  if(raw_log10_gradient)raw_log10_gradient->clear();
  if(node_probes)node_probes->clear();
  if(raw_node_probes)raw_node_probes->clear();
  if (nprobe > 0 && (!with_gradient || node_diag == nullptr)) {
    error = "curvature probe requires gradient";
    return 1;
  }
  if (request.geometric_sigma && with_gradient) {
    error = "geometric conductivity derivative is not nodal";
    return 1;
  }
  if (request.dp1_log10 != nullptr && with_gradient) {
    error = "DP1 derivative is not on shared vertices";
    return 1;
  }
  std::vector<Prediction> pred;
  std::vector<double> dquad, dvert;
  std::vector<int> mode_te, mode_tm;
  active_modes(data, freqs, mode_te, mode_tm);
  const int* te_mask = mode_te.empty() ? nullptr : mode_te.data();
  const int* tm_mask = mode_tm.empty() ? nullptr : mode_tm.data();
  std::vector<std::vector<double>> probe_q, probe_v;
  SigmaMap sigmap;
  bool fused = false;
  if (with_gradient) {
    FreqHookCtx ctx;
    ctx.data = &data;
    ctx.freqs = &freqs;
    ctx.error = &error;
    if (nprobe > 0) {
      probe_q.resize(static_cast<size_t>(nprobe));
      probe_v.resize(static_cast<size_t>(nprobe));
      ctx.probe_q = &probe_q;
      ctx.probe_v = &probe_v;
    }
    const int rc = run_forward(mesh, freqs, request, pred, error, nullptr, 0, &dquad, &dvert, inv2d_on_freq, &ctx,
                               nprobe, inv2d_on_probe, inv2d_on_probe_accum, te_mask, tm_mask, keep_factors);
    if (rc == 0) fused = true;
    else if (nprobe > 0 || rc != 9) return rc;
    else error.clear();
  }
  if (!fused) {
    const int rc0 = run_forward(mesh, freqs, request, pred, error, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0,
                                nullptr, nullptr, te_mask, tm_mask, keep_factors);
    if (rc0 != 0) return rc0;
  }
  if (freqs.empty() || pred.size() % freqs.size() != 0) {
    error = "station count mismatch";
    return 1;
  }
  const int nfreq = static_cast<int>(freqs.size());
  const int nstat = static_cast<int>(pred.size() / freqs.size());
  std::vector<double> draw;
  double* draw_ptr = nullptr;
  if (!fused && with_gradient) {
    draw.assign(static_cast<size_t>(nfreq * nstat * 6), 0.0);
    draw_ptr = draw.data();
  }
  phi = 0.0;
  if (contribute_phi_draw(pred, nstat, freqs, data, draw_ptr, -1, phi, error) != 0) return 1;
  if (!with_gradient) {
    if (predictions != nullptr) *predictions = pred;
    dphi_dy.assign(mesh.y.size(), 0.0);
    return 0;
  }
  if (!fused) {
    const int rc1 = run_forward(mesh, freqs, request, pred, error, draw.data(), nstat, &dquad, &dvert, nullptr, nullptr,
                                0, nullptr, nullptr, te_mask, tm_mask, keep_factors);
    if (rc1 != 0) return rc1;
  }
  if (predictions != nullptr) *predictions = pred;
  if (sigmap.field == nullptr && prepare_sigma_map(mesh, sigmap, error, request.forward_discretization=="hp3") != 0) return 1;
  if (apply_sigma_deriv(sigmap, mesh, rho_min, rho_max, dquad, dvert, dphi_dy, error, y_mesh, raw_log10_gradient, request.forward_discretization=="hp3") != 0) return 1;
  if (nprobe > 0) {
    node_diag->assign(mesh.y.size(), 0.0);
    if(node_probes)node_probes->reserve(nprobe);
    if (static_cast<int>(probe_q.size()) != nprobe) {
      error = "curvature probe missing derivatives";
      return 1;
    }
    for (int p = 0; p < nprobe; ++p) {
      std::vector<double> dy,raw;
      if (apply_sigma_deriv(sigmap, mesh, rho_min, rho_max, probe_q[static_cast<size_t>(p)],
                            probe_v[static_cast<size_t>(p)], dy, error, y_mesh, raw_node_probes ? &raw : nullptr, request.forward_discretization=="hp3") != 0) {
        return 1;
      }
      for (size_t i = 0; i < dy.size(); ++i) {
        if (!std::isfinite(dy[i])) {
          error = "curvature probe is non-finite";
          return 1;
        }
        (*node_diag)[i] += dy[i] * dy[i];
      }
      if(node_probes)node_probes->push_back(std::move(dy));
      if(raw_node_probes)raw_node_probes->push_back(std::move(raw));
    }
    for (size_t i = 0; i < node_diag->size(); ++i) (*node_diag)[i] *= 2.0 / static_cast<double>(nprobe);
  }
  return 0;
}

}  // namespace inv2d
