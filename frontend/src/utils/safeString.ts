export const safeString = (val: any, fallback: string = ''): string => {
  return typeof val === 'string' ? val : fallback;
};

export const safeReplace = (val: any, search: RegExp | string, replacement: string | ((...args: any[]) => string)): string => {
  return safeString(val).replace(search, replacement as any);
};

export const safeReplaceAll = (val: any, search: RegExp | string, replacement: string | ((...args: any[]) => string)): string => {
  const str = safeString(val);
  if (typeof (str as any).replaceAll === 'function') {
    return (str as any).replaceAll(search, replacement as any);
  }
  return str.replace(new RegExp(search, 'g'), replacement as any);
};
