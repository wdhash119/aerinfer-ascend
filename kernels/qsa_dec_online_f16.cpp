#include "kernel_operator.h"
using namespace AscendC;
constexpr int32_t GQ=8,D=256,BS=128;
extern "C" __global__ __aicore__ void qsa_dec_f16(
    GM_ADDR q_gm,GM_ADDR k_gm,GM_ADDR v_gm,GM_ADDR o_gm,GM_ADDR m_gm,GM_ADDR l_gm,
    int64_t Sm,int64_t splits,int64_t vlen){
  int64_t bid=GetBlockIdx(); if(bid>=splits) return;
  int64_t tot=vlen<Sm?vlen:Sm, per=((tot+splits-1)/splits+127)&~127LL;
  int64_t s0=bid*per, s1=s0+per; if(s1>tot) s1=tot;
  TPipe p;
  TBuf<TPosition::VECCALC> bq,bk,bv,bp0,bp1,bo,bsc,bex,br,bsh,bml,bm2,bexh,bwb;
  p.InitBuffer(bq,GQ*D*2);p.InitBuffer(bk,BS*D*2);p.InitBuffer(bv,BS*D*2);
  p.InitBuffer(bp0,BS*128*2);p.InitBuffer(bp1,BS*128*2);p.InitBuffer(bo,GQ*D*2);
  p.InitBuffer(bsc,GQ*128*4);p.InitBuffer(bex,192*4);p.InitBuffer(br,64*4);
  p.InitBuffer(bsh,GQ*128*2);p.InitBuffer(bml,64*4);p.InitBuffer(bm2,192*4);
  p.InitBuffer(bexh,128*2);p.InitBuffer(bwb,128*16*2);
  auto qh=bq.Get<half>(),kh=bk.Get<half>(),vh=bv.Get<half>();
  auto p0=bp0.Get<half>(),p1=bp1.Get<half>(),oh=bo.Get<half>();
  auto sc=bsc.Get<float>(),ex=bex.Get<float>(),rd=br.Get<float>();
  auto sch=bsh.Get<half>(); auto ml=bml.Get<float>(),m2=bm2.Get<float>();
  auto exh=bexh.Get<half>(),wb=bwb.Get<half>();
  GlobalTensor<half> gq,gk,gv,go;
  gq.SetGlobalBuffer((__gm__ half*)q_gm,GQ*D);gk.SetGlobalBuffer((__gm__ half*)k_gm,Sm*D);
  gv.SetGlobalBuffer((__gm__ half*)v_gm,Sm*D);go.SetGlobalBuffer((__gm__ half*)o_gm+bid*GQ*D,GQ*D);
  DataCopy(qh,gq,GQ*D);Duplicate(oh,(half)0.0f,GQ*D);Duplicate(ml,0.0f,64);
  PipeBarrier<PIPE_ALL>();
  BinaryRepeatParams mp{1,1,1,8,16,0},ap{1,1,1,8,8,8},wp{1,1,0,8,16,1};
  float mv[GQ],lv[GQ]; for(int h=0;h<GQ;++h){mv[h]=-1e30f;lv[h]=0.0f;}
  for(int64_t s=s0;s<s1;s+=BS){
    int32_t n=(int32_t)((s1-s<BS)?(s1-s):BS);
    DataCopy(kh,gk[s*D],n*D);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);DataCopy(vh,gv[s*D],n*D);SetFlag<HardEvent::MTE2_V>(EVENT_ID1);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for(int32_t h=0;h<GQ;++h){
      auto q=qh[h*D];
      Mul(p0,kh,q,128,n,mp);Mul(p1,kh[128],q[128],128,n,mp);PipeBarrier<PIPE_V>();
      Add(p0,p0,p1,128,n,ap);PipeBarrier<PIPE_V>();
      WholeReduceSum(sch[h*128],p0,128,n,1,1,8);PipeBarrier<PIPE_V>();
    }
    Cast(sc,sch,RoundMode::CAST_NONE,GQ*128);WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);PipeBarrier<PIPE_V>();
    for(int32_t h=0;h<GQ;++h){
      auto sh=sc[h*128];auto o=oh[h*D];
      if(n<128){for(int32_t t=n;t<128;++t)sh.SetValue(t,-1e30f);PipeBarrier<PIPE_ALL>();}
      ReduceMax(rd,sh,ex,128);SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
      float bm=rd.GetValue(0),mo=mv[h],mn=(bm>mo)?bm:mo;
      Adds(ex,sh,-mn,128);
      ex.SetValue(128,mo>-1e29f?(mo-mn):-100.0f);SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
      Exp(ex,ex,192);PipeBarrier<PIPE_V>();
      Cast(exh,ex,RoundMode::CAST_NONE,128);
      ReduceSum(rd,ex,m2,128);SetFlag<HardEvent::V_S>(EVENT_ID1);WaitFlag<HardEvent::V_S>(EVENT_ID1);
      float bs=rd.GetValue(0),al=(mo>-1e29f)?ex.GetValue(128):0.0f;
      mv[h]=mn;lv[h]=lv[h]*al+bs;
      Muls(o,o,(half)al,D);Brcb(wb,exh,16,{1,8});PipeBarrier<PIPE_V>();
      Mul(p0,vh,wb,128,BS,wp);Mul(p1,vh[128],wb,128,BS,wp);PipeBarrier<PIPE_V>();
      for(int32_t st=64;st>=1;st>>=1){
        Add(p0,p0,p0[st*128],128,st,ap);Add(p1,p1,p1[st*128],128,st,ap);PipeBarrier<PIPE_V>();
      }
      Add(o,o,p0,128);Add(o[128],o[128],p1,128);PipeBarrier<PIPE_V>();
    }
  }
  for(int h=0;h<GQ;++h){ml.SetValue(h,mv[h]);ml.SetValue(32+h,lv[h]);}
  PipeBarrier<PIPE_ALL>();DataCopy(go,oh,GQ*D);
  GlobalTensor<float> gm,gl;
  gm.SetGlobalBuffer((__gm__ float*)m_gm+bid*32,32);gl.SetGlobalBuffer((__gm__ float*)l_gm+bid*32,32);
  DataCopy(gm,ml,32);DataCopy(gl,ml[32],32);PipeBarrier<PIPE_ALL>();
}
