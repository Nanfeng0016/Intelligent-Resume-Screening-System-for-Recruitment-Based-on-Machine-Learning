/* 招聘简历智能筛选系统 · 通用交互 */
(function () {
  'use strict';

  // 防止重复提交 POST 表单
  document.addEventListener('submit', function (event) {
    var form = event.target;
    if (!(form instanceof HTMLFormElement)) return;
    var method = (form.getAttribute('method') || 'get').toLowerCase();
    if (method !== 'post') return;
    if (form.dataset.submitting === '1') {
      event.preventDefault();
      return;
    }
    form.dataset.submitting = '1';
    window.setTimeout(function () { form.dataset.submitting = ''; }, 5000);
    var submitBtn = event.submitter || form.querySelector('button[type="submit"]');
    if (submitBtn) {
      window.setTimeout(function () { submitBtn.disabled = true; }, 0);
    }
  }, false);

  // 提示条自动淡出（错误与警告保留更久）
  window.setTimeout(function () {
    document.querySelectorAll('.flash-success, .flash-info').forEach(function (el) {
      el.style.transition = 'opacity .4s';
      el.style.opacity = '0';
      window.setTimeout(function () {
        if (el.parentNode) el.parentNode.removeChild(el);
      }, 420);
    });
  }, 7000);

  // 页面内锚点平滑滚动
  document.querySelectorAll('a[href^="#"]').forEach(function (link) {
    link.addEventListener('click', function (e) {
      var id = link.getAttribute('href').slice(1);
      if (!id) return;
      var target = document.getElementById(id);
      if (target) {
        e.preventDefault();
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    });
  });
})();
