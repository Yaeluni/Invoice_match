// Tabs of the three-document comparison. Without JavaScript the first case stays visible.
(function () {
  const tabs = Array.from(document.querySelectorAll('.case-tabs [role="tab"]'));

  function select(tab, focus) {
    tabs.forEach((t) => {
      const active = t === tab;
      t.setAttribute('aria-selected', String(active));
      t.tabIndex = active ? 0 : -1;
      document.getElementById(t.getAttribute('aria-controls')).hidden = !active;
    });
    if (focus) tab.focus();
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => select(tab));
    tab.addEventListener('keydown', (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      e.preventDefault();
      select(tabs[(i + step + tabs.length) % tabs.length], true);
    });
  });
})();

// Demo video: a YouTube ID wins, then static/videos/demo.mp4, and a short note if there is neither yet.
(function () {
  const box = document.getElementById('demo-video');
  const video = box.querySelector('video');
  const id = box.dataset.youtube.trim();

  if (id) {
    const frame = document.createElement('iframe');
    frame.src = 'https://www.youtube-nocookie.com/embed/' + encodeURIComponent(id);
    frame.title = 'Demo video of Invoice Match';
    frame.allow = 'fullscreen; picture-in-picture; encrypted-media';
    frame.referrerPolicy = 'strict-origin-when-cross-origin';
    box.replaceChildren(frame);
    return;
  }

  function showNote(missing) {
    video.hidden = missing;
    box.querySelector('.video-slot').hidden = !missing;
  }
  // The browser can report "no source" for a moment before it starts to load, so a video that loads takes the note away.
  video.querySelector('source').addEventListener('error', () => showNote(true));
  video.addEventListener('loadedmetadata', () => showNote(false));
  if (video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) showNote(true);
})();
