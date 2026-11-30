// Visit logging (see analytics-worker). A page view is sent only after a real
// human input event, so crawlers that render JS but never interact are not counted.
// Visit any page with ?notrack once to exclude this browser permanently.
(function () {
  var EP = 'https://sgovil-api.sgovil.workers.dev/e';
  try {
    if (/[?&]notrack\b/.test(location.search)) localStorage.setItem('notrack', '1');
    if (localStorage.getItem('notrack') || navigator.webdriver || !navigator.sendBeacon) return;
  } catch (e) { return; }

  function send(kind, target) {
    navigator.sendBeacon(EP, JSON.stringify({
      k: kind, p: location.pathname + location.search, r: document.referrer, t: target || ''
    }));
  }

  var EVENTS = ['pointermove', 'pointerdown', 'scroll', 'wheel', 'keydown', 'touchstart'];
  var viewed = false;
  function view() {
    if (viewed) return;
    viewed = true;
    EVENTS.forEach(function (e) { removeEventListener(e, view, true); });
    send('view');
  }
  EVENTS.forEach(function (e) { addEventListener(e, view, { capture: true, passive: true }); });

  // CV / paper PDFs, mailto, and outbound links.
  document.addEventListener('click', function (e) {
    var a = e.target.closest && e.target.closest('a[href]');
    if (!a) return;
    var u = new URL(a.href, location.href);
    if (u.host === location.host && !/\.pdf$/i.test(u.pathname)) return;
    view();
    send('click', u.href);
  }, true);
})();
