#include <stdlib.h>
#include <string.h>
// 4 one-vs-rest L2-loss linear SVMs, dual coordinate descent; w: (nf+1)*4 (last = bias)
void fit(const long*ip,const int*ix,const float*x,const int*rows,long n,const int*y,const float*cw,int nf,float C,int ep,unsigned long seed,float*w){
  float*al=calloc(n*4,4),*Q=malloc(n*4);int*o=malloc(n*sizeof(int));
  for(long i=0;i<n;i++){long r=rows[i];float s=1;for(long j=ip[r];j<ip[r+1];j++)s+=x[j]*x[j];Q[i]=s;o[i]=i;}
  for(int e=0;e<ep;e++){
    for(long i=n-1;i>0;i--){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;long k=seed%(i+1);int t=o[i];o[i]=o[k];o[k]=t;}
    for(long q=0;q<n;q++){ if(q+8<n){long r2=rows[o[q+8]];__builtin_prefetch(ix+ip[r2]);__builtin_prefetch(x+ip[r2]);}
      long i=o[q],r=rows[i];float d[4]={0},u[4];int any=0;
      for(long j=ip[r];j<ip[r+1];j++){const float*W=w+4l*ix[j];float v=x[j];for(int c=0;c<4;c++)d[c]+=v*W[c];}
      float*B=w+4l*nf,D=1/(2*C*cw[i]);
      for(int c=0;c<4;c++){float s=y[r]==c?1:-1,g=s*(d[c]+B[c])-1+D*al[4*i+c],a=al[4*i+c],b=a-g/(Q[i]+D);if(b<0)b=0;al[4*i+c]=b;u[c]=(b-a)*s;any|=(b!=a);}
      if(any){for(long j=ip[r];j<ip[r+1];j++){float*W=w+4l*ix[j];float v=x[j];for(int c=0;c<4;c++)W[c]+=v*u[c];}for(int c=0;c<4;c++)B[c]+=u[c];}
    }}
  free(al);free(Q);free(o);}
