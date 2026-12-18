//! Depth, thickness and tangent supervision from calibrated photographs.
//! The optical weights and the axial means receive gradients. Sorting and
//! the projected positions stay detached in this auxiliary pass.
use anyhow::{Context, Result, ensure};
use brush_render::{
    MainBackend,
    camera::{Camera, focal_to_fov},
    gaussian_splats::Splats,
};
use brush_render_bwd::burn_glue::SplatForwardDiff;
use burn::{
    backend::{Autodiff, wgpu::WgpuDevice},
    tensor::{Tensor, TensorData, TensorPrimitive, s},
};
use glam::{Mat3, Quat, UVec2, Vec3, vec2};
use serde::Deserialize;
use std::{fs, path::Path};

type B = Autodiff<MainBackend>;

#[derive(Deserialize)]
struct Grid {
    f: f64,
    baseline: f64,
    d0: f64,
    cx: f64,
    cy: f64,
    step: u32,
    width: u32,
    height: u32,
    count: usize,
    rotation: [[f32; 3]; 3],
    center: [f32; 3],
    file: String,
}

struct View {
    camera: Camera,
    shape: UVec2,
    plane: [f32; 4],
    count: f32,
    target: Tensor<B, 3>,
    d0: f32,
}

pub(crate) struct Stereo {
    views: Vec<View>,
    every: u32,
    weight: f32,
}

impl Grid {
    fn calibration(&self) -> Result<(Camera, [f32; 4])> {
        let [x, y, z] = self.rotation.map(Vec3::from_array);
        let c = Vec3::from_array(self.center);
        let rot = Mat3::from_cols(x, y, z);
        ensure!(
            c.is_finite()
                && (rot.transpose() * rot).abs_diff_eq(Mat3::IDENTITY, 1e-4)
                && rot.determinant() > 0.99,
            "invalid photo axes"
        );
        ensure!(
            [self.f, self.baseline, self.d0]
                .iter()
                .all(|v| v.is_finite() && *v > 0.)
                && self.cx.is_finite()
                && self.cy.is_finite()
                && self.step > 0
                && self.width > 0
                && self.height > 0,
            "invalid stereo intrinsics"
        );
        let step = self.step as f64;
        let center_uv = vec2(
            ((self.cx + 0.5) / step / self.width as f64) as f32,
            ((self.cy + 0.5) / step / self.height as f64) as f32,
        );
        let camera = Camera::new(
            c,
            Quat::from_mat3(&rot).normalize(),
            focal_to_fov(self.f / step, self.width),
            focal_to_fov(self.f / step, self.height),
            center_uv,
        );
        let scaled = z * ((self.d0 / (self.f * self.baseline)) as f32);
        Ok((camera, [scaled.x, scaled.y, scaled.z, -scaled.dot(c)]))
    }
}

impl Stereo {
    // Explicit experimental opt-in. Bad data is fatal to the trial, never a silent RGB fallback.
    pub(crate) fn load(device: &WgpuDevice) -> Result<Option<Self>> {
        let sheets = std::env::var_os("BRUSH_PHOTO_SHEETS").is_some();
        let Some(dir) = std::env::var_os("BRUSH_PHOTO_TARGETS") else {
            ensure!(!sheets, "missing calibrated depth maps");
            return Ok(None);
        };
        ensure!(
            sheets,
            "this trainer expects --photo-sheets with depth maps"
        );
        let weight: f32 = std::env::var("BRUSH_PHOTO_WEIGHT")
            .unwrap_or_else(|_| "0.003".to_owned())
            .parse()?;
        let every: u32 = std::env::var("BRUSH_PHOTO_EVERY")
            .unwrap_or_else(|_| "4".to_owned())
            .parse()?;
        ensure!(
            every > 0 && weight.is_finite() && weight > 0.,
            "invalid depth configuration"
        );
        let path = Path::new(&dir);
        let grids: Vec<Grid> = serde_json::from_slice(&fs::read(path.join("targets.json"))?)?;
        ensure!(
            !grids.is_empty() && grids.len() <= 160,
            "no verified stereo views or view budget exceeded"
        );
        let mut total = 0_u64;
        let mut views = Vec::with_capacity(grids.len());
        for g in grids {
            let (camera, plane) = g.calibration()?;
            let n = g.width as u64 * g.height as u64;
            ensure!(
                n <= 64 * 1024 * 1024 - total && g.count > 0 && g.count as u64 <= n,
                "invalid cell budget"
            );
            total += n;
            ensure!(
                Path::new(&g.file).file_name().and_then(|s| s.to_str()) == Some(&g.file),
                "invalid view filename"
            );
            let file = path.join(&g.file);
            ensure!(
                fs::metadata(&file)?.len() == 4 * n,
                "incorrect depth map size"
            );
            let raw = fs::read(file).context("stereo target read")?;
            let data = raw
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>();
            ensure!(
                data.iter().all(|v| (0.0..1.0).contains(v))
                    && data.iter().filter(|v| **v > 0.).count() == g.count,
                "invalid depth data"
            );
            let target = Tensor::from_data(
                TensorData::new(data, [g.height as usize, g.width as usize, 1]),
                device,
            );
            views.push(View {
                camera,
                shape: UVec2::new(g.width, g.height),
                plane,
                count: g.count as f32,
                target,
                d0: g.d0 as f32,
            });
        }
        eprintln!(
            "photo sheets: {} verified pairs, {} cells, every {} weight {}",
            views.len(),
            total,
            every,
            weight
        );
        Ok(Some(Self {
            views,
            every,
            weight,
        }))
    }

    pub(crate) fn loss(&self, iter: u32, splats: &Splats<B>) -> Option<Tensor<B, 1>> {
        if iter % self.every != 0 {
            return None;
        }
        let index = (iter / self.every) as usize % self.views.len();
        let view = &self.views[index];
        let track = std::env::var_os("BRUSH_PHOTO_LOG").map(|_| (iter, index));
        Some(view.loss(splats, track) * self.weight)
    }
}

impl View {
    fn loss(&self, splats: &Splats<B>, record: Option<(u32, usize)>) -> Tensor<B, 1> {
        let device = splats.device();
        let means = splats.means.val();
        let [n, _] = means.dims();
        let axis =
            Tensor::<B, 2>::from_data(TensorData::new(self.plane[0..3].to_vec(), [1, 3]), &device);
        let depth = (means.clone() * axis).sum_dim(1) + self.plane[3];
        let q = (depth.clamp_min(0.0) + 1.0).recip();
        let channels = Tensor::cat(
            vec![
                q.clone(),
                // Preserve small variances through the 0.5 offset of SH0.
                (q.clone() - 0.5) * (q - 0.5) * 64.,
                Tensor::ones([n, 1], &device),
            ],
            1,
        );
        let dc = ((channels - 0.5) / 0.2820948).reshape([n, 1, 3]);
        let features = <B as SplatForwardDiff<_>>::render_splats(
            &self.camera,
            self.shape,
            means.set_require_grad(false).into_primitive().tensor(),
            splats.log_scales.val().into_primitive().tensor(),
            splats.rotation.val().into_primitive().tensor(),
            dc.into_primitive().tensor(),
            splats.raw_opacity.val().into_primitive().tensor(),
            Vec3::ZERO,
        );
        let img = Tensor::<B, 3>::from_primitive(TensorPrimitive::Float(features.img));
        let alpha = img.clone().slice(s![.., .., 3..4]).set_require_grad(false);
        // The constant SH channel accumulates exactly the optical mass. Use
        // this differentiable denominator to avoid an opacity bias.
        let inv = img.clone().slice(s![.., .., 2..3]).clamp_min(0.01).recip();
        let mean = img.clone().slice(s![.., .., 0..1]) * inv.clone();
        let second = img.clone().slice(s![.., .., 1..2]) * inv / 64.;
        let gt = self.target.clone();
        // Propagate 1.0px into q-space. Deep/short-baseline views also have to
        // satisfy a relative-depth gate. Keep this separate from loss scaling.
        let rem = 1.0f32 - gt.clone();
        let sigma = ((rem.clone() * rem.clone()) / self.d0).clamp_min(0.0005);
        let rel = (rem * gt.clone()).clamp_min(1e-5);
        let rel2 = rel.clone() * rel;
        let sigma2 = sigma.clone() * sigma;
        let central = mean.clone() - 0.5;
        let variance = (second - central.clone() * central).clamp_min(0.0);
        let var = variance.clone().set_require_grad(false);
        let r = mean - gt.clone();
        let err = r.clone() * r.clone();
        let e = err.clone().set_require_grad(false);
        let valid = gt.clone().greater_elem(0.).float() * alpha.clone().greater_elem(0.5).float();
        let layer = valid.clone()
            * var.clone().lower(sigma2.clone() * 16.0).float()
            * var.lower(rel2.clone() * 0.0004).float();
        let gate = layer.clone()
            * e.clone().lower(sigma2.clone() * 36.0).float()
            * e.lower(rel2 * 0.0016).float();
        // The variance of the depth centres constrains a thin sheet even when
        // two nearby lobes happen to give the correct mean. A large separation
        // or target mismatch still blocks the complete gradient.
        let penalty = (err / sigma2.clone() + 1.0).sqrt() - 1.0;
        let thickness = (variance / sigma2.clone() + 1.).log();
        let slope = tangent_cost(r, gt, gate.clone(), sigma2);
        let loss = (((penalty + thickness * 0.35) * gate.clone()).sum() + slope * 0.2) / self.count;
        if let Some((iter, index)) = record {
            let diff = (img.slice(s![.., .., 2..3]).set_require_grad(false) - alpha)
                .abs()
                .max();
            let data = Tensor::cat(
                vec![
                    valid.sum(),
                    layer.sum(),
                    gate.sum(),
                    diff,
                    loss.clone().set_require_grad(false),
                ],
                0,
            )
            .into_data()
            .to_vec::<f32>()
            .unwrap();
            assert!(
                data.iter().all(|x| x.is_finite()) && data[3] < 1e-4,
                "invalid stereo moments"
            );
            eprintln!(
                "depth_step {iter} {index} {} {} {} {} {} {} {}",
                self.d0, self.count, data[0], data[1], data[2], data[3], data[4]
            );
        }
        loss
    }
}

// Penalize the difference of neighbouring inverse-depth residuals, which
// constrains the local surface slope. Never couple samples across a silhouette.
fn tangent_cost(
    r: Tensor<B, 3>,
    gt: Tensor<B, 3>,
    valid: Tensor<B, 3>,
    noise: Tensor<B, 3>,
) -> Tensor<B, 1> {
    let [h, w, _] = r.dims();
    if h < 2 || w < 2 {
        return r.sum() * 0.;
    }
    // Compute the gradient as a discrete divergence. Only the pointwise
    // term is on the autodiff tape. This also avoids overlapping read and
    // write views of the same buffer during a wgpu slice backward pass.
    let frozen = r.clone().set_require_grad(false);
    let delta = r - frozen.clone();
    let edge = |dim: usize| {
        let pair = |z: Tensor<B, 3>| {
            if dim == 0 {
                (
                    z.clone().slice(s![1..h, .., ..]),
                    z.slice(s![0..h - 1, .., ..]),
                )
            } else {
                (
                    z.clone().slice(s![.., 1..w, ..]),
                    z.slice(s![.., 0..w - 1, ..]),
                )
            }
        };
        let (p, q) = pair(gt.clone());
        let (m, n) = pair(valid.clone());
        let (a, b) = pair(frozen.clone());
        let (x, y) = pair(noise.clone());
        let scale = (p.clone() * (1.0f32 - p.clone())).clamp_min(1e-5);
        let keep = m * n * ((p - q).abs() / scale).lower_elem(0.015).float();
        let dr = a - b;
        let v = x + y;
        let magnitude = (dr.clone() * dr.clone() / v.clone() + 1.).sqrt();
        let flux = keep.clone() * dr / (v * magnitude.clone());
        let zero = Tensor::zeros(if dim == 0 { [1, w, 1] } else { [h, 1, 1] }, &gt.device());
        let gradient =
            Tensor::cat(vec![zero.clone(), flux.clone()], dim) - Tensor::cat(vec![flux, zero], dim);
        ((magnitude - 1.) * keep).sum() + (delta.clone() * gradient).sum()
    };
    edge(0) + edge(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn grid() -> Grid {
        Grid {
            width: 33,
            height: 31,
            f: 400.,
            baseline: 1.,
            d0: 100.,
            step: 4,
            cx: 65.5,
            cy: 61.5,
            count: 1,
            rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            center: [0., 0., 0.],
            file: String::new(),
        }
    }
    #[test]
    fn rectified_pixel_center_is_preserved() {
        let mut g = grid();
        g.rotation = [[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]];
        g.center = [2., -3., 5.];
        g.cx = 21.5;
        g.cy = 69.5;
        let (camera, p) = g.calibration().unwrap();
        let size = UVec2::new(g.width, g.height);
        let world = Vec3::new(6., -2.76, 5.16);
        let local = camera.world_to_local().transform_point3(world);
        let pix = local.truncate() * camera.focal(size) / local.z + camera.center(size);
        assert!(pix.abs_diff_eq(vec2(11.5, 21.5), 0.0001));
        let q = (1. + Vec3::new(p[0], p[1], p[2]).dot(world) + p[3]).recip();
        assert!((q - 0.5).abs() < 1e-6);
        g.rotation[0][1] = -1.;
        assert!(g.calibration().is_err());
    }
    #[tokio::test]
    async fn depth_moment_gradient() {
        let dev = brush_render::burn_init_setup().await;
        let g = grid();
        let (camera, plane) = g.calibration().unwrap();
        let scene = |z: f32, gt: f32, alpha: f32| {
            let mut values = vec![0.0f32; 33 * 31];
            values[15 * 33 + 16] = gt;
            let view = View {
                camera: camera.clone(),
                shape: UVec2::new(33, 31),
                plane,
                count: 1.,
                target: Tensor::from_data(TensorData::new(values, [31, 33, 1]), &dev),
                d0: 100.,
            };
            let splats = Splats::<B>::from_raw(
                vec![0., 0., z],
                Some(vec![1., 0., 0., 0.]),
                Some(vec![-2.; 3]),
                Some(vec![0.; 3]),
                Some(vec![alpha]),
                &dev,
            );
            let loss = view.loss(&splats, None);
            (loss, splats)
        };
        for z in [3.95, 4.05] {
            let (loss, splats) = scene(z, 0.5, 3.);
            let grads = loss.backward();
            assert!(splats.raw_opacity.val().grad(&grads).is_some());
            assert!(splats.log_scales.val().grad(&grads).is_some());
            assert!(splats.rotation.val().grad(&grads).is_some());
            assert!(splats.sh_coeffs.val().grad(&grads).is_none());
            let grad = splats
                .means
                .val()
                .grad(&grads)
                .unwrap()
                .into_data_async()
                .await
                .to_vec::<f32>()
                .unwrap();
            let eps = 0.001;
            let hi = scene(z + eps, 0.5, 3.).0.into_scalar_async().await;
            let lo = scene(z - eps, 0.5, 3.).0.into_scalar_async().await;
            let numerical = (hi - lo) / (2. * eps);
            eprintln!("z={z} gradient={grad:?} finite_difference={numerical}");
            assert!(grad[0].abs() < 1e-5 && grad[1].abs() < 1e-5 && grad[2] * (z - 4.) > 0.);
            assert!((grad[2] - numerical).abs() < 0.01 * numerical.abs());
        }
        for (z, gt, alpha) in [
            (4., 0., 3.),
            (4.05, 0.5, -4.),
            (8., 0.5, 3.),
            (-1., 0.5, 3.),
        ] {
            let value = scene(z, gt, alpha).0.into_scalar_async().await;
            assert!(value.is_finite() && value.abs() < 1e-6);
        }
        // Two separated surfaces may have a plausible average but must not
        // pull each other into unobserved space (low disparity).
        let mut g = grid();
        g.d0 = 20.;
        g.baseline = 0.2;
        let (camera, plane) = g.calibration().unwrap();
        let mut values = vec![0.0f32; 33 * 31];
        values[15 * 33 + 16] = 0.5;
        let mixed = View {
            camera,
            shape: UVec2::new(33, 31),
            plane,
            count: 1.,
            target: Tensor::from_data(TensorData::new(values, [31, 33, 1]), &dev),
            d0: 20.,
        };
        let splats = Splats::<B>::from_raw(
            vec![0., 0., 3.2, 0., 0., 4.8],
            Some(vec![1., 0., 0., 0., 1., 0., 0., 0.]),
            Some(vec![-2.; 6]),
            Some(vec![0.; 6]),
            Some(vec![0., 0.]),
            &dev,
        );
        let rejected = mixed.loss(&splats, Some((0, 0))).into_scalar_async().await;
        assert!(rejected.is_finite() && rejected.abs() < 1e-6);
        // A local gradient needs two valid targets on the same surface.
        let triplet =
            |v: [f32; 4]| Tensor::<B, 3>::from_data(TensorData::new(v.to_vec(), [2, 2, 1]), &dev);
        let cost = |gt: [f32; 4], mask: [f32; 4]| {
            tangent_cost(
                triplet([0., 0.01, 0., 0.01]),
                triplet(gt),
                triplet(mask),
                triplet([1e-5; 4]),
            )
        };
        assert!(cost([0.5; 4], [1.; 4]).into_scalar_async().await > 0.);
        assert_eq!(
            cost([0.5; 4], [1., 0., 1., 0.]).into_scalar_async().await,
            0.
        );
        assert_eq!(
            cost([0.5, 0.7, 0.5, 0.7], [1.; 4])
                .into_scalar_async()
                .await,
            0.
        );
        // Both directions and an invalid neighbour. Evaluate the numerical
        // derivative independently of the divergence on the backward tape.
        let samples = [0.002, -0.003, 0.001, 0.011, 0.006, 0.007];
        let grid =
            |v: [f32; 6]| Tensor::<B, 3>::from_data(TensorData::new(v.to_vec(), [2, 3, 1]), &dev);
        let slopes = |r| {
            tangent_cost(
                r,
                grid([0.5, 0.5, 0.7, 0.5, 0.5, 0.7]),
                grid([1., 1., 1., 1., 0., 1.]),
                grid([1e-5; 6]),
            )
        };
        let input = grid(samples).require_grad();
        let tape = slopes(input.clone()).backward();
        let actual = input
            .grad(&tape)
            .unwrap()
            .into_data_async()
            .await
            .to_vec::<f32>()
            .unwrap();
        for i in 0..samples.len() {
            let mut plus = samples;
            let mut minus = samples;
            let eps = 1e-4;
            plus[i] += eps;
            minus[i] -= eps;
            let hi = slopes(grid(plus)).into_scalar_async().await;
            let lo = slopes(grid(minus)).into_scalar_async().await;
            let numeric = (hi - lo) / (2. * eps);
            assert!((actual[i] - numeric).abs() < 0.05 + 0.003 * numeric.abs());
        }
        assert_eq!(actual[4], 0.);
        assert!(actual.iter().sum::<f32>().abs() < 0.001);
        let thin = Splats::<B>::from_raw(
            vec![0., 0., 3.96, 0., 0., 4.04],
            Some(vec![1., 0., 0., 0., 1., 0., 0., 0.]),
            Some(vec![-2.; 6]),
            Some(vec![0.; 6]),
            Some(vec![0., 0.]),
            &dev,
        );
        let fg = mixed.loss(&thin, None);
        assert!(fg.clone().into_scalar_async().await > 0.);
        let gg = fg.backward();
        let xyz = thin
            .means
            .val()
            .grad(&gg)
            .unwrap()
            .into_data_async()
            .await
            .to_vec::<f32>()
            .unwrap();
        assert!(
            xyz[2] < 0. && xyz[5] > 0.,
            "bad thickness gradient: {xyz:?}"
        );
    }
}
