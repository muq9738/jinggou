// Package gaussianscripts embeds the portable photo pipeline with the application.
package gaussianscripts

import "embed"

//go:embed gaussian/portable_mvs.py gaussian/openmvs_maps.py gaussian/multiview_surface.py gaussian/visual_seeds.py
//go:embed gaussian/orbit_refine.py gaussian/observed_refine.py gaussian/automatic_surfaces.py gaussian/architectural_prior.py
var Portable embed.FS
