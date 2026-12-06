// Observable module-level state for React, plus a persisted variant.

import AsyncStorage from "@react-native-async-storage/async-storage";
import { useSyncExternalStore } from "react";

export interface Store<T> {
  get: () => T;
  set: (next: T) => void;
  subscribe: (fn: () => void) => () => void;
}

export function createStore<T>(initial: T): Store<T> {
  let value = initial;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next) {
      value = next;
      for (const l of listeners) l();
    },
    subscribe(fn) {
      listeners.add(fn);
      return () => void listeners.delete(fn);
    },
  };
}

export function useStore<T>(store: Store<T>): T {
  return useSyncExternalStore(store.subscribe, store.get);
}

export function createPersistedStore<T>(key: string, parse: (raw: string | null) => T, initial: T) {
  const store = createStore(initial);
  let loaded = false;
  const read = async () => parse(await AsyncStorage.getItem(key).catch(() => null));
  const load = async () => {
    store.set(await read());
    loaded = true;
    return store.get();
  };
  return {
    ...store,
    read,
    load,
    ensure: async () => (loaded ? store.get() : load()),
    async save(next: T) {
      store.set(next);
      loaded = true;
      await AsyncStorage.setItem(key, JSON.stringify(next)).catch(() => {});
    },
  };
}
