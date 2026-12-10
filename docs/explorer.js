const explorer = document.querySelector('#explorer');
const frame = document.querySelector('#explorer-frame');
const title = document.querySelector('#explorer-title');
const directLink = document.querySelector('#explorer-link');

if (typeof explorer?.showModal === 'function') {
  const frameLabel = frame.title;
  document.querySelectorAll('[data-projection]').forEach((link) => {
    link.addEventListener('click', (event) => {
      if (event.defaultPrevented || event.button !== 0 || event.ctrlKey ||
          event.metaKey || event.shiftKey || event.altKey) return;

      event.preventDefault();
      title.textContent = link.dataset.projection;
      frame.title = frameLabel + ' — ' + link.dataset.projection;
      directLink.href = link.href;
      explorer.showModal();
      frame.src = link.href;
    });
  });

  explorer.addEventListener('close', () => frame.removeAttribute('src'));

  frame.addEventListener('load', () => {
    // When the plot takes keyboard focus, handle Escape inside its document.
    frame.contentDocument?.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && explorer.open) explorer.close();
    });
  });
}
