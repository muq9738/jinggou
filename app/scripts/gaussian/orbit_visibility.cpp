// Estimate how much of each fitted Gaussian is visible from an input photo.
// Coordinates in the original COLMAP world. Quaternion order WXYZ. Pixel centres i+0.5.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Vec {
    double x,y,z;
    Vec operator*(double f)const{return{x*f,y*f,z*f};}
    Vec operator-(Vec v)const{return{x-v.x,y-v.y,z-v.z};}
    double dot(Vec a)const{return x*a.x+y*a.y+z*a.z;}
    Vec unit()const{return *this*(1/std::sqrt(dot(*this)));}
};
struct Splat {
    float z,u,v,a,b,c,opacity;
    int index;
    float rgb[3];
};
}

// Matrix arguments are row-major. ix locates a centre, opacity logit, three
// log scales and the WXYZ quaternion of each Gaussian in a flat PLY buffer.
#ifdef _WIN32
#define VISIBLE_API extern "C" __declspec(dllexport)
#else
#define VISIBLE_API extern "C"
#endif
VISIBLE_API int observe(const float *data,int count,int stride,const int *ix,
                        const double *cam,int width,int height,float *mass,
                        float *depth,float *transmission,
                        const uint8_t *photo,float *correction) {
    try {
        Vec R[3]={{cam[0],cam[1],cam[2]},{cam[3],cam[4],cam[5]},{cam[6],cam[7],cam[8]}};
        Vec center{cam[9],cam[10],cam[11]};
        double fx=cam[12],fy=cam[13],cx=cam[14],cy=cam[15];
        std::vector<Splat> list;
        list.reserve(count);
        for(int i=0;i<count;i++){
            const float *d=data+size_t(i)*stride;
            auto f=[&](int j)->double{return d[ix[j]];};
            Vec ray=Vec{f(0),f(1),f(2)}-center;
            double z=R[2].dot(ray);
            if(z<.01) continue;
            double opacity=1/(1+std::exp(-f(3)));
            if(opacity<1./255.) continue;
            double x=R[0].dot(ray)/z,y=R[1].dot(ray)/z;
            double u=fx*x+cx-.5,v=fy*y+cy-.5;
            // Clamp the derivative outside the projection frustum to bound wide ellipses.
            x=std::clamp(x,(-cx-.15*width)/fx,(1.15*width-cx)/fx);
            y=std::clamp(y,(-cy-.15*height)/fy,(1.15*height-cy)/fy);
            Vec du=(R[0]-R[2]*x)*(fx/z), dv=(R[1]-R[2]*y)*(fy/z);
            double qw=f(7),qx=f(8),qy=f(9),qz=f(10);
            double n=qw*qw+qx*qx+qy*qy+qz*qz;
            if(n<1e-20)return -3;
            double t=2/n;
            Vec axes[3]={
              {1-t*(qy*qy+qz*qz),t*(qx*qy+qz*qw),t*(qx*qz-qy*qw)},
              {t*(qx*qy-qz*qw),1-t*(qx*qx+qz*qz),t*(qy*qz+qx*qw)},
              {t*(qx*qz+qy*qw),t*(qy*qz-qx*qw),1-t*(qx*qx+qy*qy)}
            };
            double a=.3,b=0,c=.3;
            for(int k=0;k<3;k++) {
                double variance=std::exp(2*f(4+k));
                double l=du.dot(axes[k]),m=dv.dot(axes[k]);
                a+=variance*l*l; b+=variance*l*m; c+=variance*m*m;
            }
            if(u+3.34*std::sqrt(a)<0 || u-3.34*std::sqrt(a)>=width ||
               v+3.34*std::sqrt(c)<0 || v-3.34*std::sqrt(c)>=height) continue;
            // Keep screen covariance, not its inverse, to scan the ellipse per row.

            Splat s{float(z),float(u),float(v),float(a),float(b),float(c),float(opacity),i,{}};
            if(photo) {
                const auto dir=ray.unit();
                const double l=dir.x,m=dir.y,n=dir.z;
                const double sh[]={-.488602512*m,.488602512*n,-.488602512*l,
                    1.092548431*l*m,-1.092548431*m*n,.315391565*(3*n*n-1),
                    -1.092548431*l*n,.546274215*(l*l-m*m)};
                for(int j=0;j<3;j++) {
                    double value=.5+.282094792*f(11+j);
                    for(int k=0;k<8;k++)value+=sh[k]*f(14+j*8+k);
                    s.rgb[j]=float(std::max(0.,value));
                }
            }
            list.push_back(s);
        }
        std::sort(list.begin(),list.end(),[](const Splat &a,const Splat &b){return a.z<b.z;});
        // Reuse each camera's projected and depth-sorted splats. The first pass
        // predicts the image; the second accumulates visibility-weighted residuals.
        const size_t pixels=size_t(width)*height;
        std::vector<float> predicted(photo?3*pixels:0);
        for(int pass=0;pass<(photo?2:1);pass++) {
            if(pass==1) {
                std::fill(transmission,transmission+pixels,1.f);
                for(size_t j=0;j<3*pixels;j++)
                    predicted[j]=std::clamp(photo[j]/255.f-predicted[j],-.18f,.18f);
            }
            for(const Splat& s:list) {
                double power=2*std::log(255.*s.opacity);
                double half=std::sqrt(std::max(0.,power*s.c));
                int ymin=int(std::max(0.,std::ceil(s.v-half)));
                int ymax=int(std::min(height-1.,std::floor(s.v+half)));
                double slope=double(s.b)/s.c;
                double conditional=std::max(.3, s.a-s.b*slope);
                for(int j=ymin;j<=ymax;j++){
                    double dy=j-double(s.v),x0=s.u+slope*dy;
                    double row=dy*dy/s.c;
                    double bound=std::sqrt(std::max(0.,conditional*(power-row)));
                    int xmin=int(std::max(0.,std::ceil(x0-bound)));
                    int xmax=int(std::min(width-1.,std::floor(x0+bound)));

                    for(int i=xmin;i<=xmax;i++) {
                        const size_t idx=size_t(j)*width+i;
                        float &t=transmission[idx];
                        if(t<=.0001f) continue;
                        double dx=i-x0;
                        float alpha=std::min(.99f,s.opacity*std::exp(float(-.5*(row+dx*dx/conditional))));
                        float w=t*alpha;
                        if(!photo) {
                            mass[s.index]+=w;
                            if(t>.08f) depth[idx]=s.z;
                        } else if(pass==0) {
                            for(int k=0;k<3;k++) predicted[3*idx+k]+=w*s.rgb[k];
                        } else {
                            float *acc=correction+size_t(s.index)*4;
                            for(int k=0;k<3;k++) acc[k]+=w*predicted[3*idx+k];
                            acc[3]+=w;
                        }
                        t-=w;
                    }
                }
            }
        }
        return static_cast<int>(list.size());
    } catch(...) {return -1;}
}
