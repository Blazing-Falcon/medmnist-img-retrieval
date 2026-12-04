// Semua perilaku klien: tema, htmx, dan indikator muat. Dimuat setelah htmx.min.js.
(function () {
  if (window.htmx) {
    htmx.config.allowEval = false;
    htmx.config.responseHandling = [
      { code: '204', swap: false },
      { code: '422', swap: true },
      { code: '[23]..', swap: true },
      { code: '[45]..', swap: false, error: true }
    ];
  }

  var akar = document.documentElement;
  var tombol = document.querySelectorAll('[data-tema]');

  function tandai(t) {
    tombol.forEach(function (b) {
      b.setAttribute('aria-pressed', String(b.dataset.tema === t));
    });
  }

  tandai(akar.dataset.theme || 'terang');
  tombol.forEach(function (b) {
    b.addEventListener('click', function () {
      akar.dataset.theme = b.dataset.tema;
      try { localStorage.setItem('tema-dash', b.dataset.tema); } catch (e) {}
      tandai(b.dataset.tema);
    });
  });

  document.body.addEventListener('htmx:beforeRequest', function () {
    document.querySelectorAll('.htmx-indicator').forEach(function (e) { e.style.display = ''; });
  });
  document.body.addEventListener('htmx:afterRequest', function () {
    document.querySelectorAll('.htmx-indicator').forEach(function (e) { e.style.display = 'none'; });
  });
  document.body.addEventListener('htmx:responseError', function (ev) {
    var t = document.getElementById('isi-hasil');
    if (t && ev.detail.xhr.responseText) t.outerHTML = ev.detail.xhr.responseText;
  });
})();
