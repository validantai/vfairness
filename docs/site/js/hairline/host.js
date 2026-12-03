/*
 * Hairline host: mounts one Hairline figure on a page, without the bench's
 * controls. The page gives the figure a box, [data-hairline-host], and a place
 * for its read-out, [data-hairline-read]. A [data-hairline-note] inside the box
 * becomes the figure's note: a card with a title and a line of text that the
 * figure places in viewBox units, beside a leader it draws itself. When the
 * page also has a [data-hairline-parts] list, its children are the figure's
 * parts in order: pointing at or focusing one picks it in the figure, and the
 * part the figure shows gets the class is-linked. The figure file
 * (js/hairline/<name>.js) calls hairline({...}) once it loads. An unseen
 * pointer then walks the figure's tour, and gives way to a reader's pointer or
 * keyboard, or to the list; it does not run when the reader asked for less
 * motion.
 *
 * The engine, kernel.js, is the Hairline kernel by Lucas Marques under the MIT
 * licence (see LICENSE in this folder), vendored with its code unchanged; only
 * its five build-path comments (the upstream package's source file names) are
 * removed.
 */
(() => {
  window.hairline = (figure) => {
    const stage = document.querySelector('[data-hairline-host]');
    if (!stage) return;
    const out = document.querySelector('[data-hairline-read]');
    const parts = Array.from(document.querySelector('[data-hairline-parts]')?.children || []);
    HL.inject(document);
    stage.setAttribute('data-hairline', figure.name);
    stage.setAttribute('role', 'img');
    stage.setAttribute('aria-label', figure.means);
    const svg = HL.mk('svg', { viewBox: '0 0 400 320', 'aria-hidden': 'true' }, stage);
    const read = {
      get textContent() { return out ? out.textContent : ''; },
      set textContent(value) { if (out) out.textContent = value == null ? '' : String(value); },
    };
    const link = (k) => parts.forEach((el, j) => el.classList.toggle('is-linked', j === k));
    const card = stage.querySelector('[data-hairline-note]');
    const note = card && {
      show(title, body, [x, y, w], k) {
        card.querySelector('[data-note-title]').textContent = title;
        card.querySelector('[data-note-body]').textContent = body;
        Object.assign(card.style, { left: `${x / 4}%`, top: `${y / 3.2}%`, width: `${w / 4}%` });
        card.classList.add('is-on');
        link(k);
      },
      hide() { card.classList.remove('is-on'); link(-1); },
    };
    const fig = figure.mount({ stage, svg, read, note }, figure.range[1]);
    const lap = HL.tour(stage, figure.tour || HL.LAP);
    if (fig && fig.pick) {
      parts.forEach((el, k) => {
        const on = () => { lap?.stop?.(); fig.pick(k); };
        const off = () => fig.pick(-1);
        el.addEventListener('pointerenter', on);
        el.addEventListener('focus', on);
        el.addEventListener('pointerleave', off);
        el.addEventListener('blur', off);
      });
    }
  };
})();
