// Dipasang sebelum halaman dilukis supaya tema tidak berkedip.
(function () {
  try {
    var t = localStorage.getItem('tema-dash');
    if (t === 'gelap' || t === 'terang') document.documentElement.dataset.theme = t;
  } catch (e) {}
})();
