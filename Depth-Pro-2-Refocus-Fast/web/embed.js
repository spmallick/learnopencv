/* Drop-in, buildless iframe loader for a WordPress Custom HTML block. */
(() => {
  const name = 'OpenCVDepthRefocusEmbed';
  if (window[name]) { window[name].mount(); return; }
  const widgets = new Map();
  const mounted = new WeakSet();

  // A message must belong to this exact iframe and its configured origin.
  // Only a bounded numeric layout measurement crosses the frame boundary.
  window.addEventListener('message', (event) => {
    if (event.data?.type !== 'opencv-depth-refocus:resize') return;
    const height = event.data.height;
    if (typeof height !== 'number' || !Number.isFinite(height) || height < 100 || height > 4000) return;
    for (const [frame, origin] of widgets) {
      if (!frame.isConnected) { widgets.delete(frame); continue; }
      if (event.source === frame.contentWindow && event.origin === origin) {
        frame.style.height = `${Math.ceil(height)}px`;
        break;
      }
    }
  });

  function mount() {
    document.querySelectorAll('[data-opencv-depth-refocus]').forEach((container) => {
      if (mounted.has(container)) return;
      let url;
      try { url = new URL(container.dataset.src || '/demos/depth-refocus/', document.baseURI); } catch { return; }
      if (url.protocol !== 'https:' && url.protocol !== 'http:') return;
      mounted.add(container);
      url.searchParams.set('embed', '1');
      const frame = document.createElement('iframe');
      frame.title = container.dataset.title || 'Interactive depth refocusing';
      frame.loading = 'eager';
      frame.referrerPolicy = 'strict-origin-when-cross-origin';
      frame.style.cssText = 'display:block;width:100%;height:1100px;border:0;';
      widgets.set(frame, url.origin);
      frame.src = url.href;
      // Keep a usable route to the demo if the host blocks frames or graphics.
      const fallback = document.createElement('a');
      const standalone = new URL(url);
      standalone.searchParams.delete('embed');
      fallback.href = standalone.href;
      fallback.target = '_blank';
      fallback.rel = 'noopener';
      fallback.textContent = 'Open the refocusing demo in a new tab';
      fallback.style.cssText = 'display:inline-block;margin-top:8px;font:inherit;font-size:14px;';
      container.append(frame, fallback);
    });
  }

  window[name] = { mount };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, { once: true });
  else mount();
})();
