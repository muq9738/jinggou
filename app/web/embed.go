// Package web 内嵌界面资源；桌面窗口与浏览器共用同一份前端。
package web

import "embed"

// Files 是界面资源。
//
//go:embed index.html app.css app.js i18n.js controls.js file-browser.js command-palette.js certificate-settings.js gaussian-runtime.js video-import.js workspace-views.js viewer.html viewer.css viewer.js viewer-camera.js viewer-measure.js semantic-logic.js semantic-viewer.js refinement-transition.js preview.html preview.js vendor/cesium vendor/three vendor/3d-tiles-renderer vendor/preview-dependencies.json
var Files embed.FS
