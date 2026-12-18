package api

import (
	"github.com/muq9738/jinggou/app/internal/jobs"
	"net/http"
)

// Register the same job lifecycle under each tool. The empty scope retains the
// original aggregate API for older clients and the workbench overview.
func (s *Server) jobRoutes(mux *http.ServeMux, scope string) {
	base := "/api/jobs"
	if scope != "" {
		base = "/api/" + scope + "/jobs"
	}
	register := func(method, suffix string, handle http.HandlerFunc) {
		mux.HandleFunc(method+" "+base+suffix, func(w http.ResponseWriter, r *http.Request) {
			if scope != "" {
				r.SetPathValue("scope", scope)
				if id := r.PathValue("id"); id != "" {
					job, err := s.options.Manager.Get(id)
					if err != nil || job.Spec.QueueName() != scope {
						writeJobError(w, jobs.ErrNotFound)
						return
					}
				}
			}
			handle(w, r)
		})
	}
	register("GET", "", s.handleListJobs)
	register("POST", "", s.handleCreateJob)
	register("GET", "/{id}", s.handleGetJob)
	register("POST", "/{id}/cancel", s.handleCancelJob)
	register("POST", "/{id}/pause", s.handlePauseJob)
	register("POST", "/{id}/resume", s.handleResumeJob)
	register("POST", "/{id}/reveal", s.handleReveal)
	register("GET", "/{id}/logs", s.handleLogs)
	register("GET", "/{id}/events", s.handleEvents)
	if scope == "" || scope == jobs.Conversions || scope == jobs.Gaussian {
		register("GET", "/{id}/tiles/{path...}", s.handleTileAsset)
		register("GET", "/{id}/semantic/status", s.handleSemanticStatus)
		register("POST", "/{id}/semantic", s.handleAppendSemantic)
		register("GET", "/{id}/semantic/manifest", s.handleSemanticManifest)
		register("GET", "/{id}/semantic/points", s.handleSemanticPoints)
		register("POST", "/{id}/semantic/overrides", s.handleSemanticOverrides)
		register("POST", "/{id}/semantic/export", s.handleSemanticExport)
		register("GET", "/{id}/semantic/files/{path...}", s.handleSemanticFile)
	}
}
