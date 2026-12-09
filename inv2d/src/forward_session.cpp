// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Retained-factor HP3DataSession and parameterized session wrappers
// (RectCells, RectQ1, PSControlBasis). Split from forward.cpp for readability.

#include "inv2d/forward_internal.hpp"
#include "inv2d/hp3_interval.h"
#include "inv2d/probe_random.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/phase.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
using namespace fwd_internal;

struct HP3DataSession::Impl {
  typedef int (*Info)(int*,int*,int*,int*);
  typedef int (*JT)(int,const double*,int,double*,int,double*,int);
  typedef int (*JV)(int,const double*,int,const double*,int,double*,int);
  typedef int (*SurveyJT)(const double*,int,int,double*,int,double*,int);
  typedef int (*SurveyJV)(const double*,int,const double*,int,double*,int,int);
  typedef void (*Close)();
  ForwardMesh mesh;
  std::vector<Datum> data;
  std::vector<double> freqs, model, gradient, residual;
  ForwardRequest request;
  std::vector<Prediction> predictions;
  std::vector<int> observation_rows;
  SigmaMap map;
  std::unique_ptr<RectCells> cells;
  std::unique_ptr<RectQ1> q1;
  std::unique_ptr<PSControlModel> ps;
  PSControlCache ps_cache;
  std::vector<Q1Stencil> q1quad,q1vert;
  std::vector<int> qcell, vcell;
  std::unique_ptr<RectCellQuadrature> cut_packet;
  std::vector<int> cut_orders;
  std::string cut_order_fingerprint;
  std::vector<double> qsigma, vsigma;
  struct CertificateSample { int patch=-1; double y=0.,z=0.; };
  std::vector<PSLocalPatch> certificate_patches;
  std::vector<CertificateSample> certificate_samples;
  std::vector<double> certificate_quad,certificate_station;
  std::vector<int> certificate_station_ids;
  bool certificate_material_ready=false;

  std::array<hp3_interval::Real,9> certificate_weights(const CertificateSample& sample) const {
    using namespace hp3_interval;
    const auto& patch=certificate_patches.at(sample.patch);
    const Real dy=Real(sample.y)-patch.origin[0],dz=Real(sample.z)-patch.origin[1];
    const Real a=dy*patch.ds[0]+dz*patch.ds[1],b=dy*patch.dt[0]+dz*patch.dt[1];
    const Real basis[6]={1.,a,b,square(a),a*b,square(b)};
    std::array<Real,9> out{};
    for(int j=0;j<9;++j) for(int k=0;k<6;++k)out[j]+=basis[k]*patch.polynomial[k][j];
    return out;
  }
  int prepare_certificate_material(std::string& error) {
    using namespace hp3_interval;
    if(certificate_material_ready)return 0;
    if(!map.field || nv!=static_cast<int>(model.size()) || nq!=static_cast<int>(mesh.attr.size()*100)) {
      error="HP3 gradient certificate requires a nodal PS material map";return 1;
    }
    certificate_patches=map.field->local_patches();
    if(certificate_patches.size()!=map.earth.tri.size()*2) {
      error="HP3 PS certificate has incomplete microtriangle coverage";return 1;
    }
    std::vector<Real> values(map.m.size()),gy(map.m.size()),gz(map.m.size());
    for(int v=0;v<nv;++v) if(map.remap[v]>=0)values[map.remap[v]]=model[v];
    for(std::size_t i=0;i<values.size();++i) for(const auto& col:map.jac[i]) {
      gy[i]+=values[col.index]*col.dgy;gz[i]+=values[col.index]*col.dgz;
    }
    certificate_samples.assign(nq,{});
    certificate_quad.resize(2*static_cast<std::size_t>(nq));
    int earth=0;
    for(std::size_t t=0;t<mesh.attr.size();++t) {
      if(mesh.attr[t]<0) {
        for(int q=0;q<100;++q) certificate_quad[2*(100*t+q)]=
            certificate_quad[2*(100*t+q)+1]=map.sigma_quad.at(100*t+q);
        continue;
      }
      const int i=map.remap[mesh.tri[3*t]],j=map.remap[mesh.tri[3*t+1]],k=map.remap[mesh.tri[3*t+2]];
      for(int q=0;q<100;++q) {
        auto& sample=certificate_samples[100*t+q];
        material_point(map.earth.y[i],map.earth.z[i],map.earth.y[j],map.earth.z[j],
                       map.earth.y[k],map.earth.z[k],q,true,sample.y,sample.z);
        int parent=earth;
        int local=map.field->local_patch_at(parent,sample.y,sample.z);
        // Match the production value lookup when its parent is insufficient.
        if(local<0) for(parent=0;parent<static_cast<int>(map.earth.tri.size()/3);++parent) {
          local=map.field->local_patch_at(parent,sample.y,sample.z);
          if(local>=0)break;
        }
        if(local<0) {error="HP3 PS sample could not be located";return 1;}
        sample.patch=6*parent+local;
        const auto w=certificate_weights(sample);
        const auto& patch=certificate_patches.at(sample.patch);
        Real m;
        for(int v=0;v<3;++v) {
          const auto id=patch.id[v];
          m+=w[v]*values[id]+w[3+2*v]*gy[id]+w[4+2*v]*gz[id];
        }
        const auto sigma=hp3_conductivity({m.lo,m.hi});
        if(!(sigma.lower>0.) || !std::isfinite(sigma.upper)) {
          error="HP3 PS quadrature conductivity interval unavailable";return 1;
        }
        certificate_quad[2*(100*t+q)]=sigma.lower;
        certificate_quad[2*(100*t+q)+1]=sigma.upper;
      }
      ++earth;
    }
    certificate_station_ids=mesh.station;
    std::sort(certificate_station_ids.begin(),certificate_station_ids.end());
    if(certificate_station_ids.size()!=static_cast<std::size_t>(ns) ||
        std::adjacent_find(certificate_station_ids.begin(),certificate_station_ids.end())!=certificate_station_ids.end()) {
      error="HP3 certificate station indexing differs from retained bank";return 1;
    }
    certificate_station.resize(2*static_cast<std::size_t>(ns));
    for(int i=0;i<ns;++i) {
      const auto id=certificate_station_ids[i];
      if(id<0 || id>=nv || map.remap[id]<0) {error="HP3 station lacks an earth PS node";return 1;}
      const auto sigma=hp3_conductivity({model[id],model[id]});
      if(!(sigma.lower>0.) || !std::isfinite(sigma.upper)) {
        error="HP3 PS station conductivity interval unavailable";return 1;
      }
      certificate_station[2*i]=sigma.lower;certificate_station[2*i+1]=sigma.upper;
    }
    certificate_material_ready=true;
    return 0;
  }
  std::vector<Hp3Bounds> map_certificate_gradient(const std::vector<hp3_interval::Real>& quad,
                                                const std::vector<hp3_interval::Real>& station) const {
    using namespace hp3_interval;
    std::vector<Real> earth(map.m.size());
    for(std::size_t q=0;q<quad.size();++q) {
      const auto& sample=certificate_samples[q];
      if(sample.patch<0 || quad[q].zero())continue;
      const auto w=certificate_weights(sample);
      const auto& patch=certificate_patches[sample.patch];
      for(int v=0;v<3;++v) {
        const auto id=patch.id[v];
        earth[id]+=quad[q]*w[v];
        for(const auto& col:map.jac[id])
          earth[col.index]+=quad[q]*(w[3+2*v]*col.dgy+w[4+2*v]*col.dgz);
      }
    }
    std::vector<Hp3Bounds> out(nv,{0.,0.});
    for(int i=0;i<nv;++i)if(map.remap[i]>=0)out[i]={earth[map.remap[i]].lo,earth[map.remap[i]].hi};
    for(int i=0;i<ns;++i) {
      auto& v=out[certificate_station_ids[i]];
      const Real x=Real(v.lower,v.upper)+station[i];
      v={x.lo,x.hi};
    }
    return out;
  }
  void* pin=nullptr;
  Info info=nullptr; JT jt=nullptr; JV jv=nullptr; Close close=nullptr;
  SurveyJT survey_jt=nullptr;
  using BandJT=int(*)(const double*,int,int,const int*,int,double* const*,int,double* const*,int);
  BandJT band_jt=nullptr;
  std::vector<int> gradient_bands;
  std::vector<std::vector<double>> band_columns;
  SurveyJV survey_jv=nullptr;
  using SelectedJV=int(*)(const double*,int,const double*,int,double*,int,int,const int*);
  SelectedJV selected_jv=nullptr;
  std::size_t epoch=0, forwards=0, adjoints=0, jvps=0;
  int ns=0,nq=0,nv=0;
  bool ready=false, have_gradient=false;
  double phi=0;
  Impl(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r)
      :mesh(std::move(m)),data(std::move(d)),freqs(std::move(f)),request(std::move(r)) {
    request.lib_path=absolute_path(request.lib_path);request.work_dir=absolute_path(request.work_dir);
  }
  ~Impl(){
    if(pin){if(epoch!=0 && epoch==mt2d_wrapper_epoch && close){close();++mt2d_wrapper_epoch;}dlclose(pin);}
  }
  int identity(std::string& error) const {
    if(!ready || epoch!=mt2d_wrapper_epoch){error="HP3 session invalidated by another forward call";return 1;}
    return 0;
  }
  void environment(EnvGuard& env) const {
    env.set("MT2D_QUASI_STATIC","1");env.set("MT2D_SOLVER","pardiso");env.set("MT2D_PARDISO_MODE","c6");
    env.set("MT2D_PARDISO_FACTORS","2");env.set("MT2D_AIR_DTN","0");
  }
  int pin_library(std::string& error){
    if(pin){if(info&&jt&&jv&&close)return 0;error="HP3 library lacks retained-factor session API";return 1;}
    pin=dlopen(request.lib_path.c_str(),RTLD_NOW);
    if(!pin){error="cannot pin HP3 library";return 1;}
    info=reinterpret_cast<Info>(dlsym(pin,"mt2d_session_info"));
    jt=reinterpret_cast<JT>(dlsym(pin,"mt2d_session_jt"));jv=reinterpret_cast<JV>(dlsym(pin,"mt2d_session_jv"));
    band_jt=reinterpret_cast<BandJT>(dlsym(pin,"mt2d_session_survey_jt_bands"));
    survey_jt=reinterpret_cast<SurveyJT>(dlsym(pin,"mt2d_session_survey_jt"));
    survey_jv=reinterpret_cast<SurveyJV>(dlsym(pin,"mt2d_session_survey_jv"));
    selected_jv=reinterpret_cast<SelectedJV>(dlsym(pin,"mt2d_session_survey_jv_selected"));
    close=reinterpret_cast<Close>(dlsym(pin,"mt2d_session_close"));
    if(!info||!jt||!jv||!close){error="HP3 library lacks retained-factor session API";return 1;}
    return 0;
  }
  int datum_row(size_t d,int& index,int& slot,double& raw_scale,double& value,std::string&error) const {
    const Datum& one=data[d];
    index=observation_rows[d];
    const Prediction* p=&predictions[index];
    switch(one.q){
      case Quantity::Log10RhoTe:slot=0;value=std::log10(p->rho_te);raw_scale=1/(std::log(10.)*p->rho_te);break;
      case Quantity::PhaseTe:slot=1;value=p->phase_te;raw_scale=-1;break;
      case Quantity::Log10RhoTm:slot=2;value=std::log10(p->rho_tm);raw_scale=1/(std::log(10.)*p->rho_tm);break;
      case Quantity::PhaseTm:slot=3;value=p->phase_tm;raw_scale=-1;break;
      default:error="HP3 session supports TE/TM observations only";return 1;
    }
    if(!std::isfinite(value)||!std::isfinite(raw_scale)){error="nonfinite HP3 session prediction";return 1;}
    return 0;
  }
  int index_observations(std::string& error) {
    if (predictions.size()!=freqs.size()*static_cast<std::size_t>(ns)) {
      error="HP3 prediction shape mismatch";return 1;
    }
    if (!observation_rows.empty()) return 0;
    std::vector<int> rows;
    rows.reserve(data.size());
    for (const Datum& datum:data) {
      const int f=nearest_frequency(freqs,datum.freq_hz);
      int row=-1;
      double distance=1.;
      if (f>=0) for (int s=0;s<ns;++s) {
        const int k=f*ns+s;
        const double dy=std::abs(predictions[k].y_m-datum.x_m);
        if (dy<=distance && (row<0 || dy<distance)) {
          row=k;distance=dy;
        }
      }
      if (row<0) {
        error="HP3 session observation does not match a prediction";return 1;
      }
      rows.push_back(row);
    }
    observation_rows=std::move(rows);
    return 0;
  }
  int forward(const std::vector<double>& full,std::string&error){
    if(ready && identity(error))return 1;
    if(!valid_element_orders(mesh,request,error)||!q1_preflight(mesh,freqs,request,error)||!ps_control_preflight(mesh,freqs,request,error))return 1;
    if(request.forward_discretization!="hp3" || request.geometric_sigma || request.dp1_log10 || request.element_log10 || request.nlevel || request.lattice_grid || (request.cell_model && !cells) || (request.q1_model && !q1) || (request.ps_control_model && !ps)){
      error="HP3 session requires nodal PS hp3 material";return 1;
    }
    if(full.size()!=(ps?static_cast<size_t>(ps->basis.parameter_count()):q1?static_cast<size_t>(q1->size()):cells?static_cast<size_t>(cells->size()):mesh.rho.size()) || data.empty() || freqs.empty()){error="HP3 session model/data shape mismatch";return 1;}
    for(const Datum& d:data)if(d.q==Quantity::TipperRe||d.q==Quantity::TipperIm || !(d.sigma>0) || !std::isfinite(d.sigma)||!std::isfinite(d.value)){
      error="HP3 session requires finite positive-error TE/TM observations";return 1;
    }
    if(ps)for(double m:full)if(!cell_material_representable(m)){error="unrepresentable PS control";return 1;}
    if(q1)for(double m:full)if(!cell_material_representable(m)){error="unrepresentable Q1 material";return 1;}
    if(cells){
      if(!cell_material_representable(cells->background_log10)){
        error="unrepresentable rectangular-cell background material";return 1;
      }
      for(double m:full)if(!cell_material_representable(m)){
        error="unrepresentable rectangular-cell material";return 1;
      }
    }
    std::vector<double> next_rho(full.size());
    for(size_t i=0;i<full.size();i++){
      const double rho=std::pow(10.,full[i]);if(!std::isfinite(full[i])||!std::isfinite(rho)||!(rho>0)){error="nonfinite HP3 session model";return 1;}
      next_rho[i]=rho;
    }
    if(request.cell_cut_quadrature && !cells){error="cut quadrature requires RectCells session";return 1;}
    if(request.cell_cut_quadrature||q1||ps){
      if(mesh.station.empty()||!std::isfinite(request.side_sigma)||!(request.side_sigma>0)||!std::isfinite(request.side_depth_left)||!std::isfinite(request.side_depth_right)){error="invalid cut boundary/stations";return 1;}
      for(double rho:mesh.rho)if(!std::isfinite(rho)||!(rho>0)){error="invalid cut mesh resistivity";return 1;}
      for(double f:freqs)if(!std::isfinite(f)||!(f>0)){error="invalid cut frequency";return 1;}
      for(const Datum& d:data){
        if(!std::isfinite(d.x_m)||!std::isfinite(d.freq_hz)||nearest_frequency(freqs,d.freq_hz)<0||static_cast<int>(d.q)<0||static_cast<int>(d.q)>3){error="cut observation does not match TE/TM geometry";return 1;}
        bool matched=false;for(int v:mesh.station)if(v>=0&&static_cast<size_t>(v)<mesh.y.size()&&std::abs(mesh.y[v]-d.x_m)<=1.)matched=true;
        if(!matched){error="cut observation does not match a station";return 1;}
      }
    }
    if(ps){
      PSControlModel next{ps->basis,full};
      if(ps_cache.qbase.empty()&&!prepare_ps_cache(mesh,next,ps_cache,error))return 1;
      if(!valid_ps_samples(next,ps_cache,error))return 1;
    }
    if(q1){if(prepare_q1(error))return 1;}
    if(cells){if(prepare_cells(error))return 1;}
    if(pin_library(error))return 1;
    if(request.cell_cut_quadrature){typedef int(*Capability)();auto cap=reinterpret_cast<Capability>(dlsym(pin,"mt2d_hp3_adjoint_version"));if(!cap||cap()!=2){error="HP3 SIGQ3 capability unavailable";return 1;}}
    std::vector<int> te,tm;active_modes(data,freqs,te,tm);
    ready=false;have_gradient=false;gradient.clear();band_columns.clear();model.clear();
    certificate_material_ready=false;
    if(ps){
      ps->log10_rho=full;model=full;nq=static_cast<int>(mesh.attr.size())*100;nv=static_cast<int>(mesh.y.size());qsigma.assign(nq,0);vsigma.assign(nv,0);
      for(size_t t=0;t<mesh.attr.size();++t)if(ps_cache.qbase[t]>=0)for(int q=0;q<100;++q){size_t row=ps_cache.qbase[t]+q;qsigma[t*100+q]=std::pow(10.,-ps_row_value(ps->basis,ps_cache.qparent[row],ps_cache.qw.data()+9*row,full));}
      for(int v=0;v<nv;++v)if(ps_cache.vparent[v]>=0)vsigma[v]=std::pow(10.,-ps_row_value(ps->basis,ps_cache.vparent[v],ps_cache.vw.data()+9*v,full));
    }else if(q1){
      q1->log10_rho=full;model=full;
      for(int k=0;k<nq;++k)qsigma[k]=q1quad[k].ids[0]>=0?std::pow(10.,-q1_stencil_value(q1quad[k],model,q1->bg_log10_rho)):0;
      for(int k=0;k<nv;++k)vsigma[k]=q1vert[k].ids[0]>=0?std::pow(10.,-q1_stencil_value(q1vert[k],model,q1->bg_log10_rho)):0;
    }else if(cells){
      cells->log10_rho=full;request.cell_model=cells.get();model=full;
      for(int k=0;k<nq;++k)if(qcell[k]>=0)qsigma[k]=std::pow(10.,-model[qcell[k]]);
      for(int k=0;k<nv;++k)if(vcell[k]>=0)vsigma[k]=std::pow(10.,-model[vcell[k]]);
    }
    else mesh.rho=std::move(next_rho);
    ++forwards;
    int rc=run_forward_impl(mesh,freqs,request,predictions,error,nullptr,0,nullptr,nullptr,nullptr,nullptr,0,nullptr,nullptr,te.data(),tm.data(),true,cells?&qcell:nullptr,cells?&vcell:nullptr,cut_packet.get(),cut_packet?&cut_orders:nullptr,q1?&q1quad:nullptr,q1?&q1vert:nullptr,ps?&ps_cache:nullptr, (cells||q1||ps)?nullptr:&map);
    epoch=mt2d_wrapper_epoch;
    if(rc)return rc;
    int nf=0;const int expected_nq=cells?static_cast<int>(qcell.size()):static_cast<int>(mesh.attr.size())*100;
    if(info(&nf,&ns,&nq,&nv)!=0 || nf!=static_cast<int>(freqs.size()) || ns<1 || nv!=static_cast<int>(mesh.rho.size()) || nq!=expected_nq){
      error="HP3 retained factor bank dimensions mismatch";return 1;
    }
    model=full;
    if(index_observations(error))return 1;
    residual.resize(data.size());phi=0;
    for(size_t d=0;d<data.size();d++){
      int index,slot;double scale,value;
      if(datum_row(d,index,slot,scale,value,error))return 1;
      bool phase=slot==1||slot==3;
      // Match the established wrapped residual, with sign chosen for dphi=2 J_w^T r.
      residual[d]=-(phase?phase_delta(data[d].value,value):data[d].value-value)/data[d].sigma;
      phi+=residual[d]*residual[d];
    }
    ready=true;return 0;
  }
  int prepare_q1(std::string&error){
    (void)error;
    if(q1quad.empty()){
      nq=static_cast<int>(mesh.attr.size())*100;nv=static_cast<int>(mesh.y.size());q1quad.resize(nq);q1vert.resize(nv);
      for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0){int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];
        for(int v:{a,b,c})q1vert[v]=q1_stencil(*q1,mesh.y[v],mesh.z[v]);
        for(int q=0;q<100;++q){double y,z;material_point(mesh.y[a],mesh.z[a],mesh.y[b],mesh.z[b],mesh.y[c],mesh.z[c],q,true,y,z);q1quad[t*100+q]=q1_stencil(*q1,y,z);}
      }
    }
    qsigma.assign(nq,0);vsigma.assign(nv,0);return 0;
  }
  int prepare_cells(std::string&error){
    if(mesh.y.size()!=mesh.z.size() || mesh.y.size()!=mesh.rho.size() || mesh.tri.size()!=mesh.attr.size()*3){
      error="cell session geometry shape mismatch";return 1;
    }
    for(int v:mesh.tri)if(v<0 || static_cast<size_t>(v)>=mesh.y.size()){
      error="cell session triangle vertex out of bounds";return 1;
    }
    if(request.cell_cut_quadrature)for(int v:mesh.station){
      if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid cut station";return 1;}
      bool earth=false;for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0)for(int j=0;j<3;++j)earth=earth||mesh.tri[3*t+j]==v;
      if(!earth){error="cut station has no underground support";return 1;}
    }
    // Geometry-only assignments survive every model update. Air is never a parameter.
    if(qcell.empty()){
      if(request.cell_cut_quadrature){try{cut_orders=request.element_orders.empty()?fixed_hp3_cut_orders(mesh):request.element_orders;cut_order_fingerprint=order_hash(cut_orders);cut_packet.reset(new RectCellQuadrature(build_rect_cell_quadrature(mesh,*cells,cut_orders)));}catch(const std::exception& ex){error=ex.what();return 1;}if(cut_packet->total_points()>static_cast<size_t>(std::numeric_limits<int>::max())){error="cut quadrature exceeds native integer capacity";return 1;}}
      nq=cut_packet?static_cast<int>(cut_packet->total_points()):static_cast<int>(mesh.attr.size())*100;nv=static_cast<int>(mesh.rho.size());
      qcell.assign(nq,-1);vcell.assign(nv,-1);if(cut_packet)qcell=cut_packet->cell;
      for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0){
        int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];
        for(int v:{a,b,c})vcell[v]=cells->cell_at(mesh.y[v],mesh.z[v]);
        if(!cut_packet)for(int q=0;q<100;++q){double y,z;material_point(mesh.y[a],mesh.z[a],mesh.y[b],mesh.z[b],mesh.y[c],mesh.z[c],q,true,y,z);qcell[t*100+q]=cells->cell_at(y,z);}
      }
    }
    if(cut_packet && (order_hash(cut_orders)!=cut_order_fingerprint || (!request.element_orders.empty()&&cut_orders!=request.element_orders))){error="cut geometry/order cache fingerprint mismatch";return 1;}
    qsigma.assign(nq,0.);vsigma.assign(nv,0.);
    return 0;
  }
  int material_transpose(const std::vector<double>&dq,const std::vector<double>&dv,std::vector<double>&out,std::string&error){
    if(ps){out.assign(ps->basis.parameter_count(),0.);const double ln10=std::log(10.);
      for(size_t t=0;t<mesh.attr.size();++t)if(ps_cache.qbase[t]>=0)for(int q=0;q<100;++q){size_t row=ps_cache.qbase[t]+q,k=t*100+q;ps_row_scatter(ps->basis,ps_cache.qparent[row],ps_cache.qw.data()+9*row,-ln10*qsigma[k]*dq[k],out);}
      for(int v=0;v<nv;++v)if(ps_cache.vparent[v]>=0)ps_row_scatter(ps->basis,ps_cache.vparent[v],ps_cache.vw.data()+9*v,-ln10*vsigma[v]*dv[v],out);return 0;
    }
    if(q1){out.assign(q1->size(),0.);const double ln10=std::log(10.);for(int k=0;k<nq;++k)if(q1quad[k].ids[0]>=0)for(int j=0;j<4;++j)out[q1quad[k].ids[j]]-=ln10*qsigma[k]*dq[k]*q1quad[k].weights[j];for(int k=0;k<nv;++k)if(q1vert[k].ids[0]>=0)for(int j=0;j<4;++j)out[q1vert[k].ids[j]]-=ln10*vsigma[k]*dv[k]*q1vert[k].weights[j];return 0;}
    if(!cells){std::vector<double>unused;return apply_sigma_deriv(map,mesh,0.,0.,dq,dv,unused,error,nullptr,&out,true,true);}
    out.assign(cells->size(),0.);const double ln10=std::log(10.);
    for(int k=0;k<nq;++k)if(qcell[k]>=0)out[qcell[k]]-=ln10*qsigma[k]*dq[k];
    // Include every native direct vertex term, not just a presumed station subset.
    for(int k=0;k<nv;++k)if(vcell[k]>=0)out[vcell[k]]-=ln10*vsigma[k]*dv[k];
    return 0;
  }
  bool valid_bands(const std::vector<int>& bands,std::string& error) const {
    if (bands.empty() || bands.size()!=freqs.size()) {
      error="HP3 frequency partition must contain one label per retained frequency";return false;
    }
    std::vector<bool> present(bands.size(),false);
    for (int b:bands) {
      if (b<0 || static_cast<size_t>(b)>=bands.size()) {
        error="HP3 frequency band out of range";return false;
      }
      present[b]=true;
    }
    const auto first_empty=std::find(present.begin(),present.end(),false);
    if (std::find(first_empty,present.end(),true)!=present.end()) {
      error="HP3 frequency bands must have contiguous labels";return false;
    }
    return true;
  }
  int data_covector_draw(const std::vector<double>& weights,std::vector<double>& draw,std::string& error) {
    if (weights.size()!=data.size()) {error="HP3 VJP data covector size mismatch";return 1;}
    draw.assign(static_cast<size_t>(ns)*freqs.size()*6,0.);
    for (size_t d=0;d<data.size();++d) {
      int index,slot;double scale,value;
      if (datum_row(d,index,slot,scale,value,error)) return 1;
      auto& entry=draw[static_cast<size_t>(index)*6+slot];
      entry+=weights[d]*scale/data[d].sigma;
      if (!std::isfinite(entry)) {error="nonfinite HP3 VJP data covector";return 1;}
    }
    return 0;
  }
  // Labels and retained-model identity are checked by the caller.
  int grouped_adjoint(const std::vector<double>& draw,const std::vector<int>& bands,
      std::vector<std::vector<double>>& columns,std::string& error) {
    if (!band_jt) {error="HP3 library lacks retained frequency-band adjoint";return 1;}
    const int count=*std::max_element(bands.begin(),bands.end())+1;
    std::vector<std::vector<double>> quad(count),vertex(count),next(count);
    std::vector<double*> qp(count),vp(count);
    for (int b=0;b<count;++b) {
      quad[b].resize(nq);vertex[b].resize(nv);
      qp[b]=quad[b].data();vp[b]=vertex[b].data();
    }
    EnvGuard env(request.work_dir);
    environment(env);
    ++adjoints;
    if (band_jt(draw.data(),ns,static_cast<int>(freqs.size()),bands.data(),count,qp.data(),nq,vp.data(),nv)) {
      error="HP3 retained frequency-band adjoint failed";return 1;
    }
    for (int b=0;b<count;++b) if (material_transpose(quad[b],vertex[b],next[b],error)) return 1;
    columns.swap(next);
    return 0;
  }
  int raw_adjoint(const std::vector<double>& draw, std::vector<double>& out, std::string& error) {
    std::vector<double> dq(nq,0.),dv(nv,0.);
    EnvGuard env(request.work_dir);
    environment(env);
    ++adjoints;
    if (survey_jt && freqs.size()>1) {
      if (survey_jt(draw.data(),ns,static_cast<int>(freqs.size()),dq.data(),nq,dv.data(),nv)) {
        error="HP3 retained survey adjoint failed";return 1;
      }
    } else {
      std::vector<double> q(nq),v(nv);
      for (std::size_t f=0;f<freqs.size();++f) {
        if (jt(static_cast<int>(f),draw.data()+f*ns*6,ns,q.data(),nq,v.data(),nv)) {
          error="HP3 retained-factor adjoint failed";return 1;
        }
        for (int k=0;k<nq;++k) dq[k]+=q[k];
        for (int k=0;k<nv;++k) dv[k]+=v[k];
      }
    }
    return material_transpose(dq,dv,out,error);
  }
  int adjoint(std::string&error){
    if(identity(error))return 1;
    if(have_gradient)return 0;
    std::vector<double> draw(static_cast<size_t>(ns)*freqs.size()*6,0.);
    for (std::size_t d=0;d<data.size();++d) {
      int index,slot;double scale,value;
      if (datum_row(d,index,slot,scale,value,error)) return 1;
      draw[static_cast<std::size_t>(index)*6+slot]+=2.*residual[d]*scale/data[d].sigma;
    }
    if (gradient_bands.empty()) {
      if (raw_adjoint(draw,gradient,error)) return 1;
    } else {
      if (grouped_adjoint(draw,gradient_bands,band_columns,error)) return 1;
      gradient.assign(model.size(),0.);
      for (auto& column:band_columns) for (size_t i=0;i<gradient.size();++i) {
        gradient[i]+=column[i];
        column[i]*=.5; // draw contains the gradient of ||r||^2; expose J_w^T r.
      }
    }
    have_gradient=true;return 0;
  }
};
HP3DataSession::HP3DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r)
  :impl_(new Impl(std::move(m),std::move(d),std::move(f),std::move(r))){}
HP3DataSession::HP3DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const RectCells&c)
  :impl_(new Impl(std::move(m),std::move(d),std::move(f),std::move(r))){
  c.validate();impl_->cells.reset(new RectCells(c));impl_->request.cell_model=impl_->cells.get();
}
HP3DataSession::HP3DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const RectQ1&q)
  :impl_(new Impl(std::move(m),std::move(d),std::move(f),std::move(r))){q.validate();impl_->q1.reset(new RectQ1(q));impl_->request.q1_model=impl_->q1.get();}
HP3DataSession::HP3DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const PSControlBasis&basis)
  :impl_(new Impl(std::move(m),std::move(d),std::move(f),std::move(r))){
  // The explicit immutable basis is authoritative; caller-owned material objects
  // are never retained. Conflicting overrides still fail the normal preflight.
  if(impl_->request.ps_control_model)throw std::invalid_argument("session PS basis requires no raw PS model override");
  PSControlModel model{basis,std::vector<double>(basis.parameter_count(),2.)};auto check=impl_->request;check.ps_control_model=&model;std::string error;
  if(!valid_element_orders(impl_->mesh,check,error)||!ps_control_preflight(impl_->mesh,impl_->freqs,check,error))throw std::invalid_argument(error);
  impl_->ps.reset(new PSControlModel(std::move(model)));impl_->request.ps_control_model=impl_->ps.get();
}
HP3CellDataSession::HP3CellDataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const RectCells&c)
 :session_(new HP3DataSession(std::move(m),std::move(d),std::move(f),std::move(r),c)){}
HP3CellDataSession::~HP3CellDataSession()=default;
int HP3CellDataSession::evaluate(const std::vector<double>&m,bool a,double&p,std::vector<double>&g,std::vector<double>&r,std::vector<Prediction>&v,std::string&e){return session_->evaluate(m,a,p,g,r,v,e);}
int HP3CellDataSession::jvp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->jvp(m,d,o,e);}
int HP3CellDataSession::vjp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->vjp(m,d,o,e);}
int HP3CellDataSession::probe_columns(const std::vector<double>&m,int n,std::vector<std::vector<double>>&o,std::string&e){return session_->probe_columns(m,n,o,e);}
std::size_t HP3CellDataSession::full_forward_calls()const{return session_->full_forward_calls();}
std::size_t HP3CellDataSession::adjoint_calls()const{return session_->adjoint_calls();}
std::size_t HP3CellDataSession::jvp_calls()const{return session_->jvp_calls();}
HP3Q1DataSession::HP3Q1DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const RectQ1&c)
 :session_(new HP3DataSession(std::move(m),std::move(d),std::move(f),std::move(r),c)){}
HP3Q1DataSession::~HP3Q1DataSession()=default;
int HP3Q1DataSession::evaluate(const std::vector<double>&m,bool a,double&p,std::vector<double>&g,std::vector<double>&r,std::vector<Prediction>&v,std::string&e){return session_->evaluate(m,a,p,g,r,v,e);}
int HP3Q1DataSession::jvp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->jvp(m,d,o,e);}
int HP3Q1DataSession::vjp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->vjp(m,d,o,e);}
int HP3Q1DataSession::probe_columns(const std::vector<double>&m,int n,std::vector<std::vector<double>>&o,std::string&e){return session_->probe_columns(m,n,o,e);}
std::size_t HP3Q1DataSession::full_forward_calls()const{return session_->full_forward_calls();}
std::size_t HP3Q1DataSession::adjoint_calls()const{return session_->adjoint_calls();}
std::size_t HP3Q1DataSession::jvp_calls()const{return session_->jvp_calls();}
HP3PSControlDataSession::HP3PSControlDataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const PSControlBasis&c)
 :session_(new HP3DataSession(std::move(m),std::move(d),std::move(f),std::move(r),c)){}
HP3PSControlDataSession::~HP3PSControlDataSession()=default;
int HP3PSControlDataSession::evaluate(const std::vector<double>&m,bool a,double&p,std::vector<double>&g,std::vector<double>&r,std::vector<Prediction>&v,std::string&e){return session_->evaluate(m,a,p,g,r,v,e);}
int HP3PSControlDataSession::jvp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->jvp(m,d,o,e);}
int HP3PSControlDataSession::vjp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->vjp(m,d,o,e);}
int HP3PSControlDataSession::probe_columns(const std::vector<double>&m,int n,std::vector<std::vector<double>>&o,std::string&e){return session_->probe_columns(m,n,o,e);}
std::size_t HP3PSControlDataSession::full_forward_calls()const{return session_->full_forward_calls();}
std::size_t HP3PSControlDataSession::adjoint_calls()const{return session_->adjoint_calls();}
std::size_t HP3PSControlDataSession::jvp_calls()const{return session_->jvp_calls();}
HP3DataSession::~HP3DataSession()=default;
std::size_t HP3DataSession::full_forward_calls()const{return impl_->forwards;}
std::size_t HP3DataSession::adjoint_calls()const{return impl_->adjoints;}
std::size_t HP3DataSession::jvp_calls()const{return impl_->jvps;}
bool HP3DataSession::supports_selected_jvp(std::string& error) {
  error.clear();
  if (impl_->pin_library(error)) return false;
  if (impl_->selected_jv) return true;
  error = "HP3 forward library missing frequency-selected back-solve API";
  return false;
}
int HP3DataSession::evaluate(const std::vector<double>&m,bool with_gradient,double&phi,std::vector<double>&g,
    std::vector<double>&r,std::vector<Prediction>&p,std::string&error){
  error.clear();g.clear();r.clear();p.clear();
  try{
    if(impl_->ready && impl_->identity(error))return 1;
    if(!impl_->ready || m!=impl_->model){if(impl_->forward(m,error))return 1;}
    if(with_gradient && impl_->adjoint(error))return 1;
    phi=impl_->phi;r=impl_->residual;p=impl_->predictions;if(with_gradient)g=impl_->gradient;
    return 0;
  }catch(const std::exception& ex){error=ex.what();return 1;}
}
int HP3DataSession::certify_misfit(const std::vector<double>& m,Hp3MisfitCertificate& result,
                                   std::string& error,bool refine) {
  return certify(m,result,0.,nullptr,{},error,refine);
}
int HP3DataSession::certify_gradient(const std::vector<double>& m,double target,
    Hp3MisfitCertificate& fit,Hp3GradientCertificate& gradient,std::string& error,
    const Hp3AdjointObserver& observer,bool refine) {
  return certify(m,fit,target,&gradient,observer,error,refine);
}
int HP3DataSession::certify(const std::vector<double>& m,Hp3MisfitCertificate& result,double target,
    Hp3GradientCertificate* gradient,const Hp3AdjointObserver& observer,std::string& error,bool refine) {
  using namespace hp3_interval;
  result={};if(gradient)*gradient={};error.clear();
  try {
    Impl& s=*impl_;
    if(s.identity(error))return 1;
    if(m!=s.model){error="HP3 enclosure requires the exact retained model";return 1;}
    using Enclosure=int(*)(int,int,int,double*,double*);
    using Export=void(*)(void*,int,const double*,const double*,double,double);
    using PsEnclosure=int(*)(int,int,int,int,double*,double*,const double*,const double*,const double*,
        double*,double*,Export,void*);
    auto enclose=reinterpret_cast<Enclosure>(dlsym(s.pin,"mt2d_session_hp3_enclosure"));
    auto ps_enclose=reinterpret_cast<PsEnclosure>(dlsym(s.pin,refine ?
        "mt2d_session_hp3_ps_refined_enclosure" : "mt2d_session_hp3_ps_enclosure"));
    const bool nodal=!s.cells && !s.q1 && !s.ps;
    if(nodal && (!ps_enclose || s.prepare_certificate_material(error))) {
      if(error.empty())error=refine ? "HP3 library lacks the refined PS enclosure interface" :
          "HP3 library lacks the nodal PS enclosure interface";
      return 1;
    }
    if(!nodal && (gradient || !enclose)) {error="HP3 certificate interface unavailable for this material";return 1;}
    EnvGuard env(s.request.work_dir);s.environment(env);
    for(auto& sum:result.sum_squares)sum={0.,0.};
    std::vector<std::vector<std::size_t>> rows[2];
    for(auto& mode:rows)mode.resize(s.freqs.size());
    for(std::size_t i=0;i<s.data.size();++i) {
      int index,slot;double scale,value;
      if(s.datum_row(i,index,slot,scale,value,error))return 1;
      const int mode=slot/2;
      rows[mode].at(index/s.ns).push_back(i);
      ++result.count[mode];
    }
    std::vector<double> boxes(static_cast<std::size_t>(s.ns)*8);
    for(int mode=0;mode<2;++mode) {
      std::vector<Real> quad(gradient?s.nq:0),station(gradient?s.ns:0);
      std::vector<double> q(2*quad.size()),v(2*station.size());
      bool complete=true,called_adjoint=false;
      for(std::size_t f=0;f<s.freqs.size();++f) {
        if(rows[mode][f].empty())continue;
        double stats[4]{};
        Hp3FrequencyCertificate system;
        system.frequency=s.freqs[f];system.mode=mode;
        const int rc=nodal ? ps_enclose(static_cast<int>(f),mode,s.ns,s.nq,boxes.data(),stats,
            s.certificate_quad.data(),s.certificate_station.data(),nullptr,nullptr,nullptr,nullptr,nullptr) :
            enclose(static_cast<int>(f),mode,s.ns,boxes.data(),stats);
        if(rc==0) {
          system.residual_upper=stats[0];system.coercivity_lower=stats[1];system.available=true;
        }
        result.systems.push_back(system);
        std::vector<Real> weights(gradient ? 4*s.ns : 0);
        bool smooth=system.available;
        for(const auto i:rows[mode][f]) {
          const auto& datum=s.data[i];
          const auto id=s.observation_rows[i]%s.ns;
          const bool phase=datum.q==Quantity::PhaseTe || datum.q==Quantity::PhaseTm;
          Hp3Bounds squared;
          if(system.available) {
            const double* x=boxes.data()+8*id;
            const Hp3ComplexBounds n{{x[0],x[1]},{x[2],x[3]}},d{{x[4],x[5]},{x[6],x[7]}};
            const Hp3Bounds scale{stats[2],stats[3]};
            squared=hp3_residual_square(n,d,scale,phase,datum.value,datum.sigma);
            if(gradient) {
              Hp3ComplexBounds w;
              if(!hp3_misfit_weight(n,d,scale,phase,datum.value,datum.sigma,result.count[mode],target,w))
                smooth=false;
              else {
                weights[4*id]+=Real(w.real.lower,w.real.upper);
                weights[4*id+2]+=Real(w.imag.lower,w.imag.upper);
              }
            }
          }
          result.sum_squares[mode]=hp3_sum_squares(result.sum_squares[mode],squared);
        }
        if(!gradient)continue;
        Hp3AdjointSystemCertificate adj;
        adj.frequency=s.freqs[f];adj.mode=mode;
        if(smooth) {
          std::vector<double> draw(4*s.ns);
          for(int i=0;i<s.ns;++i) {
            const auto r=weights[4*i],im=weights[4*i+2];
            draw[4*i]=r.lo;draw[4*i+1]=r.hi;draw[4*i+2]=im.lo;draw[4*i+3]=im.hi;
          }
          auto capture=[](void* user,int ndof,const double* rhs,const double* residual,double c,double r) {
            auto& out=*static_cast<Hp3AdjointSystemCertificate*>(user);
            out.rhs_upper=c;out.residual_upper=r;
            out.rhs.reserve(ndof);out.residual.reserve(ndof);
            for(int i=0;i<ndof;++i) {
              const auto a=rhs+4*i,b=residual+4*i;
              out.rhs.push_back({{a[0],a[1]},{a[2],a[3]}});
              out.residual.push_back({{b[0],b[1]},{b[2],b[3]}});
            }
          };
          if(!called_adjoint){++s.adjoints;called_adjoint=true;}
          if(ps_enclose(static_cast<int>(f),mode,s.ns,s.nq,boxes.data(),stats,s.certificate_quad.data(),
                s.certificate_station.data(),draw.data(),q.data(),v.data(),capture,&adj)==0
             && std::isfinite(adj.rhs_upper) && std::isfinite(adj.residual_upper)) {
            adj.available=true;
            for(int i=0;i<s.nq;++i)quad[i]+=Real(q[2*i],q[2*i+1]);
            for(int i=0;i<s.ns;++i)station[i]+=Real(v[2*i],v[2*i+1]);
          }
        }
        complete=complete && adj.available;
        if(observer)observer(adj);
        Hp3AdjointSystemCertificate summary;
        summary.frequency=adj.frequency;summary.mode=adj.mode;
        summary.rhs_upper=adj.rhs_upper;summary.residual_upper=adj.residual_upper;
        summary.available=adj.available;
        gradient->systems.push_back(std::move(summary));
      }
      if(gradient && complete && result.count[mode])
        gradient->gradient[mode]=s.map_certificate_gradient(quad,station);
    }
    return 0;
  } catch(const std::exception& ex) { error=ex.what();return 1; }
}
int HP3DataSession::jvp(const std::vector<double>&at,const std::vector<double>&direction,std::vector<double>&out,std::string&error){
  return jvp_selected(at,direction,{},out,error);
}

int HP3DataSession::jvp_selected(const std::vector<double>&at,const std::vector<double>&direction,
    const std::vector<int>& selected,std::vector<double>&out,std::string&error){
  error.clear();out.clear();
  try{
    Impl& s=*impl_;if(s.identity(error))return 1;
    if(at!=s.model || direction.size()!=s.model.size()){error="HP3 JVP requires the exact retained model and full nodal direction";return 1;}
    for(double v:direction)if(!std::isfinite(v)){error="nonfinite HP3 direction";return 1;}
    if (!selected.empty() && (selected.size()!=s.freqs.size() || !s.selected_jv ||
        std::any_of(selected.begin(),selected.end(),[](int value) {return value<0;}) ||
        std::none_of(selected.begin(),selected.end(),[](int value) {return value>0;}))) {
      error="invalid frequency selection or unavailable HP3 selected tangent";
      return 1;
    }
    std::vector<double> dq(s.nq,0.),dv(s.nv,0.);const double ln10=std::log(10.);
    if(s.ps){
      for(size_t t=0;t<s.mesh.attr.size();++t)if(s.ps_cache.qbase[t]>=0)for(int q=0;q<100;++q){size_t row=s.ps_cache.qbase[t]+q,k=t*100+q;dq[k]=-ln10*s.qsigma[k]*ps_row_value(s.ps->basis,s.ps_cache.qparent[row],s.ps_cache.qw.data()+9*row,direction);}
      for(int v=0;v<s.nv;++v)if(s.ps_cache.vparent[v]>=0)dv[v]=-ln10*s.vsigma[v]*ps_row_value(s.ps->basis,s.ps_cache.vparent[v],s.ps_cache.vw.data()+9*v,direction);
    }else if(s.q1){
      for(int k=0;k<s.nq;++k)if(s.q1quad[k].ids[0]>=0){double value=0;for(int j=0;j<4;++j)value+=s.q1quad[k].weights[j]*direction[s.q1quad[k].ids[j]];dq[k]=-ln10*s.qsigma[k]*value;}
      for(int k=0;k<s.nv;++k)if(s.q1vert[k].ids[0]>=0){double value=0;for(int j=0;j<4;++j)value+=s.q1vert[k].weights[j]*direction[s.q1vert[k].ids[j]];dv[k]=-ln10*s.vsigma[k]*value;}
    }else if(s.cells){
      for(int k=0;k<s.nq;++k)if(s.qcell[k]>=0)dq[k]=-ln10*s.qsigma[k]*direction[s.qcell[k]];
      for(int k=0;k<s.nv;++k)if(s.vcell[k]>=0)dv[k]=-ln10*s.vsigma[k]*direction[s.vcell[k]];
    }else{
    std::vector<double> md(s.map.m.size()),gy,gz;
    for(size_t i=0;i<direction.size();i++)if(s.map.remap[i]>=0)md[s.map.remap[i]]=direction[i];
    vertex_gradients(s.map.earth,md,gy,gz);Field tangent(s.map.earth,md,gy,gz);
    int et=0;
    for(size_t t=0;t<s.mesh.attr.size();t++)if(s.mesh.attr[t]>=0){
      int id[3]={s.map.remap[s.mesh.tri[3*t]],s.map.remap[s.mesh.tri[3*t+1]],s.map.remap[s.mesh.tri[3*t+2]]};
      for(int q=0;q<100;q++){
        double x,z,dm;material_point(s.map.earth.y[id[0]],s.map.earth.z[id[0]],s.map.earth.y[id[1]],s.map.earth.z[id[1]],s.map.earth.y[id[2]],s.map.earth.z[id[2]],q,true,x,z);
        if(!tangent.value_in_triangle(et,x,z,dm)){error="HP3 tangent point outside PS cell";return 1;}
        dq[t*100+q]=-ln10*s.map.sigma_quad[t*100+q]*dm;
      }
      ++et;
    }
    for(int id:s.mesh.station)dv[id]=-ln10/s.mesh.rho[id]*direction[id];
    }
    std::vector<double> raw(static_cast<size_t>(s.ns)*s.freqs.size()*6,0.);
    EnvGuard env(s.request.work_dir);s.environment(env);++s.jvps;
    if (!selected.empty()) {
      if (s.selected_jv(dq.data(),s.nq,dv.data(),s.nv,raw.data(),s.ns,
                        static_cast<int>(s.freqs.size()),selected.data())) {
        error="HP3 selected tangent failed";return 1;
      }
    } else if (s.survey_jv && s.freqs.size()>1) {
      if (s.survey_jv(dq.data(),s.nq,dv.data(),s.nv,raw.data(),s.ns,static_cast<int>(s.freqs.size()))) {
        error="HP3 retained survey tangent failed";return 1;
      }
    } else {
      for (std::size_t f=0;f<s.freqs.size();++f)
        if (s.jv(static_cast<int>(f),dq.data(),s.nq,dv.data(),s.nv,raw.data()+f*s.ns*6,s.ns)) {
          error="HP3 retained-factor tangent failed";return 1;
        }
    }
    out.resize(s.data.size());
    for(size_t d=0;d<s.data.size();d++){
      int index,slot;double scale,value;if(s.datum_row(d,index,slot,scale,value,error))return 1;
      out[d]=raw[static_cast<size_t>(index)*6+slot]*scale/s.data[d].sigma;
      if(!std::isfinite(out[d])){error="nonfinite HP3 weighted tangent";return 1;}
    }
    return 0;
  }catch(const std::exception& ex){error=ex.what();return 1;}
}


int HP3DataSession::vjp(const std::vector<double>&at,const std::vector<double>&weights,
    std::vector<double>&out,std::string&error){
  error.clear();out.clear();
  try{
    Impl& s=*impl_;if(s.identity(error))return 1;
    if(at!=s.model||weights.size()!=s.data.size()){error="HP3 VJP requires exact retained model and weighted-data shape";return 1;}
    std::vector<double>draw;
    if (s.data_covector_draw(weights,draw,error)) return 1;
    return s.raw_adjoint(draw,out,error);
  }catch(const std::exception&ex){error=ex.what();return 1;}
}

int HP3DataSession::vjp_by_frequency_band(const std::vector<double>& at,const std::vector<double>& weights,
    const std::vector<int>& bands,std::vector<std::vector<double>>& columns,std::string& error) {
  error.clear();columns.clear();
  try {
    Impl& s=*impl_;
    if (s.identity(error) || !s.valid_bands(bands,error)) return 1;
    if (at!=s.model) {error="HP3 frequency-band VJP requires exact retained model";return 1;}
    std::vector<double> draw;
    if (s.data_covector_draw(weights,draw,error)) return 1;
    return s.grouped_adjoint(draw,bands,columns,error);
  } catch (const std::exception& ex) {error=ex.what();return 1;}
}
int HP3DataSession::set_gradient_frequency_bands(const std::vector<int>& bands,std::string& error) {
  error.clear();
  Impl& s=*impl_;
  if (bands==s.gradient_bands) return 0;
  if (!bands.empty()) {
    if (!s.valid_bands(bands,error) || s.pin_library(error)) return 1;
    if (!s.band_jt) {error="HP3 library lacks retained frequency-band adjoint";return 1;}
  }
  s.gradient_bands=bands;
  s.band_columns.clear();
  s.have_gradient=false;
  return 0;
}
const std::vector<std::vector<double>>& HP3DataSession::gradient_frequency_bands() const {
  static const std::vector<std::vector<double>> empty;
  const Impl& s=*impl_;
  return (s.have_gradient && s.ready && s.epoch==mt2d_wrapper_epoch)?s.band_columns:empty;
}

int HP3DataSession::probe_columns(const std::vector<double>&at,int count,
    std::vector<std::vector<double>>&out,std::string&error){
  error.clear();out.clear();
  try{
    Impl& s=*impl_;if(s.identity(error))return 1;
    if(at!=s.model || count<0){error="HP3 probes require the exact retained model and a nonnegative column count";return 1;}
    std::vector<std::vector<double>> columns;
    columns.reserve(static_cast<size_t>(count));
    std::vector<double> draw(static_cast<size_t>(s.ns)*s.freqs.size()*6);
    for (int p=0;p<count;++p) {
      std::fill(draw.begin(),draw.end(),0.);
      double ignored=0.;
      if (contribute_phi_draw(s.predictions,s.ns,s.freqs,s.data,draw.data(),-1,ignored,error,p)) return 1;
      std::vector<double> raw;
      if (s.raw_adjoint(draw,raw,error)) return 1;
      columns.push_back(std::move(raw));
    }
    out=std::move(columns);return 0;
  }catch(const std::exception&ex){error=ex.what();return 1;}
}

}  // namespace inv2d
