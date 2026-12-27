// Standalone sustained throughput and submission probe. No model state.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cupti.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CHECK(expr) do { auto rc=(expr); if (rc!=0) { fprintf(stderr,"%s failed (%d) line %d\n",#expr,int(rc),__LINE__); exit(1); } } while (0)
using Clock=std::chrono::steady_clock;
constexpr int MiB=1<<20;
cudaStream_t stream;
cudaEvent_t begin_event,end_event;

template<int Mode> __global__ void traffic(const uint4* in,uint4* out,int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 sum={0,0,0,0};
    for(int i=t;i<n;i+=blockDim.x*gridDim.x){
        if constexpr (Mode==0) {
            uint4 v=__ldcg(in+i);
            sum.x+=v.x; sum.y+=v.y; sum.z+=v.z; sum.w+=v.w;
        } else if constexpr (Mode==1) {
            out[i]=make_uint4(i,i+1,i+2,i+3);
        } else {
            out[i]=in[i];
        }
    }
    if constexpr (Mode==0) out[t]=sum;
}
__global__ void shared_read(unsigned *sink) {
    __shared__ volatile unsigned tile[1024];
    unsigned t=threadIdx.x;
    for(int i=t;i<1024;i+=256) tile[i]=i+blockIdx.x;
    __syncthreads();
    unsigned sum=0;
    #pragma unroll 16
    for(int i=0;i<512;i++) sum+=tile[(i*32+t)&1023];
    sink[blockIdx.x*256+t]=sum;
}
__global__ void empty(){}
template<class Op> void measure(const char* name,int reps,double bytes,Op op,double flop=0){
    for(int i=0;i<5;i++) op();
    CHECK(cudaStreamSynchronize(stream));
    for(int trial=0;trial<5;trial++){
        CHECK(cudaEventRecord(begin_event,stream));
        auto start=Clock::now();
        for(int i=0;i<reps;i++) op();
        double host=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/reps;
        CHECK(cudaEventRecord(end_event,stream));
        CHECK(cudaEventSynchronize(end_event));
        CHECK(cudaGetLastError());
        float ms;
        CHECK(cudaEventElapsedTime(&ms,begin_event,end_event));
        double us=1000.0*ms/reps;
        printf("%s,%d,%d,%.6f,%.6f,%.5f,%.5f\n",name,trial,reps,host,us,bytes/us/1e3,flop/us/1e6);
    }
}
void gemm(void* a,void* b,void* c,void* ws,cudaDataType_t dt){
    const int d=4096;
    cublasLtHandle_t h;
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t input,output;
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtCreate(&h));
    CHECK(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t trans=CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    CHECK(cublasLtMatrixLayoutCreate(&input,dt,d,d,d));
    CHECK(cublasLtMatrixLayoutCreate(&output,CUDA_R_16BF,d,d,d));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t cap=32*MiB;
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));
    cublasLtMatmulHeuristicResult_t alg;
    int count=0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(h,desc,input,input,output,output,pref,1,&alg,&count));
    if(!count) exit(2);
    float alpha=1,beta=0;
    bool fp8=dt==CUDA_R_8F_E4M3;
    CHECK(cudaMemset(a,fp8?32:60,32*MiB));
    CHECK(cudaMemset(b,fp8?32:60,32*MiB));
    CHECK(cudaDeviceSynchronize());
    measure(fp8?"fp8":"bf16",25,0,[&]{
        CHECK(cublasLtMatmul(h,desc,&alpha,a,input,b,input,&beta,c,output,c,output,&alg.algo,ws,cap,stream));
    },2.0*d*d*d);
    unsigned short val;
    CHECK(cudaMemcpy(&val,c,2,cudaMemcpyDeviceToHost));
    if(!val || (val&0x7f80)==0x7f80) exit(3);
    CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CHECK(cublasLtMatrixLayoutDestroy(input));
    CHECK(cublasLtMatrixLayoutDestroy(output));
    CHECK(cublasLtMatmulDescDestroy(desc));
    CHECK(cublasLtDestroy(h));
}
int main(int argc,char** argv){
    CHECK(cudaSetDevice(0));
    if(argc>1 && !strcmp(argv[1],"cupti")){
        uint32_t version=0;
        CHECK(cuptiGetVersion(&version));
        auto rc=cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
        const char* desc=nullptr;
        cuptiGetResultString(rc,&desc);
        printf("CUPTI v%u activity enable %d %s\n",version,int(rc),desc);
        if(!rc) CHECK(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        return 0;
    }
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p,0));
    fprintf(stderr,"%s sm%d%d SM=%d L2=%d VRAM=%zu bus=%d shared/SM=%zu regs/SM=%d cuBLASLt=%zu\n",p.name,p.major,p.minor,p.multiProcessorCount,p.l2CacheSize,p.totalGlobalMem,p.memoryBusWidth,p.sharedMemPerMultiprocessor,p.regsPerMultiprocessor,cublasLtGetVersion());
    size_t free_bytes,total;
    CHECK(cudaMemGetInfo(&free_bytes,&total));
    if(free_bytes<2048ULL*MiB || p.major!=12 || p.minor!=0) return 4;
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CHECK(cudaEventCreate(&begin_event));
    CHECK(cudaEventCreate(&end_event));
    uint4 *a,*b,*c,*ws;
    const int bytes=512*MiB;
    CHECK(cudaMalloc(&a,bytes)); CHECK(cudaMalloc(&b,bytes));
    CHECK(cudaMalloc(&c,32*MiB)); CHECK(cudaMalloc(&ws,32*MiB));
    CHECK(cudaMemset(a,37,bytes));
    CHECK(cudaDeviceSynchronize());
    puts("name,trial,reps,cpu_submit_us,event_us,GB_per_s,TFLOP_per_s");
    int grid=26*8;
    measure("read",50,bytes,[&]{traffic<0><<<grid,256,0,stream>>>(a,b,bytes/16);});
    measure("write",50,bytes,[&]{traffic<1><<<grid,256,0,stream>>>(a,b,bytes/16);});
    measure("copy",50,bytes*2,[&]{traffic<2><<<grid,256,0,stream>>>(a,b,bytes/16);});
    measure("l2",300,16*MiB,[&]{traffic<0><<<grid,256,0,stream>>>(a,b,MiB);});
    measure("shared",300,grid*256*512*4,[&]{shared_read<<<grid,256,0,stream>>>((unsigned*)b);});
    measure("launch",1000,0,[]{empty<<<1,1,0,stream>>>();});
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    for(int i=0;i<100;i++) empty<<<1,1,0,stream>>>();
    CHECK(cudaStreamEndCapture(stream,&graph));
    CHECK(cudaGraphInstantiate(&exec,graph,0));
    measure("graph100",200,0,[&]{CHECK(cudaGraphLaunch(exec,stream));});
    CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(graph));
    void* host;
    CHECK(cudaMallocHost(&host,16*MiB));
    memset(host,17,16*MiB);
    for(int n:{64,16*MiB}){
        measure(n==64?"h2d64":"h2d16MiB",100,n,[&]{CHECK(cudaMemcpyAsync(a,host,n,cudaMemcpyHostToDevice,stream));});
        measure(n==64?"d2h64":"d2h16MiB",100,n,[&]{CHECK(cudaMemcpyAsync(host,a,n,cudaMemcpyDeviceToHost,stream));});
    }
    CHECK(cudaFreeHost(host));
    gemm(a,b,c,ws,CUDA_R_16BF);
    gemm(a,b,c,ws,CUDA_R_8F_E4M3);
    CHECK(cudaFree(a)); CHECK(cudaFree(b)); CHECK(cudaFree(c)); CHECK(cudaFree(ws));
    CHECK(cudaEventDestroy(begin_event)); CHECK(cudaEventDestroy(end_event)); CHECK(cudaStreamDestroy(stream));
}
