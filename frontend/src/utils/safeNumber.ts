export const safeNumber = (val: any, fallback: number = 0): number => {
  return typeof val === 'number' && !isNaN(val) ? val : fallback;
};

export const safeToFixed = (val: any, digits: number = 2, fallback: number = 0): string => {
  return safeNumber(val, fallback).toFixed(digits);
};
