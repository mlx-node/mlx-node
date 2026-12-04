// Adapted from mlxfast TrackFastMoE.route, 8981cef5.
// MIT, copyright 2026 Layr Labs, Inc.; see ../MLXFAST-LICENSE.txt.
R"metal(
// Preserve probability-first routing, including BF16 rounding before stable
// top-k and the sequential ten-term normalization. A selected-logit softmax
// would change ties and scores for this checkpoint.
const uint row = MULTI_ROW ? threadgroup_position_in_grid.y : 0u;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint PER_THREAD = E / 128u;
constexpr uint PER_LANE = E / 32u;
threadgroup float maxima[32], sums[32];
threadgroup T probs[E];
float values[PER_THREAD];
if (sg == 0) { maxima[lane] = -INFINITY; sums[lane] = 0; }
float maximum = -INFINITY;
for (uint i=0;i<PER_THREAD;++i) { values[i]=float(logits[row*E+tid*PER_THREAD+i]); maximum=maximum<values[i]?values[i]:maximum; }
threadgroup_barrier(mem_flags::mem_threadgroup);
maximum=simd_max(maximum);
if(lane==0)maxima[sg]=maximum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0) {maximum=simd_max(maxima[lane]);if(lane==0)maxima[0]=maximum;}
threadgroup_barrier(mem_flags::mem_threadgroup);
float normalizer=0;
for(uint i=0;i<PER_THREAD;++i) {values[i]=metal::fast::exp(values[i]-maxima[0]);normalizer+=values[i];}
normalizer=simd_sum(normalizer);
if(lane==0)sums[sg]=normalizer;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0) {normalizer=simd_sum(sums[lane]);if(lane==0)sums[0]=normalizer;}
threadgroup_barrier(mem_flags::mem_threadgroup);
normalizer=1/sums[0];
for(uint i=0;i<PER_THREAD;++i)probs[tid*PER_THREAD+i]=T(values[i]*normalizer);
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg!=0)return;
float p[PER_LANE];bool taken[PER_LANE];
for(uint i=0;i<PER_LANE;++i){p[i]=float(probs[lane+i*32]);taken[i]=false;}
T selected[TOP_K]={};uint indices[TOP_K]={};
for(uint i=0;i<TOP_K;++i){
 float best=-INFINITY;uint id=0;
 for(uint j=0;j<PER_LANE;++j){uint e=lane+j*32;if(!taken[j] && (p[j]>best || (p[j]==best && e>id))){best=p[j];id=e;}}
 float maximum=simd_max(best);
 uint winner=simd_max(best==maximum?id:0u);
 if(isnan(normalizer))winner=(E-1u)-i;
 indices[(TOP_K-1u)-i]=winner;selected[(TOP_K-1u)-i]=probs[winner];
 for(uint j=0;j<PER_LANE;++j)if(lane+j*32==winner)taken[j]=true;
}
T denominator=T(0);
for(uint i=0;i<TOP_K;++i){
 denominator=T(selected[i]+denominator);
}
if(lane<TOP_K){ids[row*TOP_K+lane]=indices[lane];scores[row*TOP_K+lane]=T(selected[lane]/denominator);}
)metal"
