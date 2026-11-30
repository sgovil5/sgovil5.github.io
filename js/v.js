// Visit logging (see analytics-worker). Every page a person actually sees is
// counted; crawlers are filtered by the worker (user agent, hosting networks)
// and here (automation flag). Prerendered or never-shown tabs are not counted.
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

  function view() {
    if (document.prerendering || document.visibilityState !== 'visible') return;
    document.removeEventListener('visibilitychange', view);
    document.removeEventListener('prerenderingchange', view);
    send('view');
  }
  document.addEventListener('visibilitychange', view);
  document.addEventListener('prerenderingchange', view);
  view();

  // CV / paper PDFs, mailto, and outbound links.
  document.addEventListener('click', function (e) {
    var a = e.target.closest && e.target.closest('a[href]');
    if (!a) return;
    var u = new URL(a.href, location.href);
    if (u.host === location.host && !/\.pdf$/i.test(u.pathname)) return;
    send('click', u.href);
  }, true);
})();
