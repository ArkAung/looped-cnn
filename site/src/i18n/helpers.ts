export type Lang = 'en' | 'my';

export function pick<T>(lang: Lang, en: T, my: T): T {
  return lang === 'my' ? my : en;
}
