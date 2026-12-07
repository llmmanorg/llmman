export interface Playing {
  done: Promise<void>;
  cancel(): void;
}

/** A `Playing` that `end()`s once: `cleanup` runs, then `done` settles. `cancel` is `end`. */
export function playing(cleanup: () => void = () => {}) {
  let ended = false;
  let finish: () => void = () => {};
  const done = new Promise<void>((resolve) => (finish = resolve));
  const end = () => {
    if (ended) return;
    ended = true;
    cleanup();
    finish();
  };
  return { done, cancel: end, end, ended: () => ended };
}
