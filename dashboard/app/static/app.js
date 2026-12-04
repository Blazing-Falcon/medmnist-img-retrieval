// Semua perilaku klien: tema, htmx, dan indikator muat. Dimuat setelah htmx.min.js.
(function () {
  if (window.htmx) {
    htmx.config.allowEval = false;
    // Galat unggahan membawa kartu pesan (dengan HX-Retarget); tukar juga, jangan dibuang.
    htmx.config.responseHandling = [
      { code: '204', swap: false },
      { code: '[23]..', swap: true },
      { code: '[45]..', swap: true, error: true }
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

  // Zona unggah: tarik-lepas mengisi input berkas yang sama dengan tombol pilih berkas.
  document.addEventListener('alpine:init', function () {
    Alpine.data('dropzone', function () {
      return {
        di_atas: false,
        nama: 'PNG, JPEG, WebP, BMP, TIFF · maks 5 MB',
        get kelas() { return this.di_atas ? 'aktif' : ''; },
        masuk: function () { this.di_atas = true; },
        keluar: function () { this.di_atas = false; },
        jatuhkan: function (e) {
          this.di_atas = false;
          if (e.dataTransfer.files.length) {
            this.$refs.masukan.files = e.dataTransfer.files;
            this.pilih();
          }
        },
        pilih: function () {
          var f = this.$refs.masukan.files[0];
          if (f) this.nama = f.name + ' · ' + (f.size / 1048576).toFixed(1).replace('.', ',') + ' MB';
        }
      };
    });
  });
})();
