export const INPUT_LABELS = [
  'Hunger Level',
  'Food Distance',
  'Smell Fox',
  'Fox Distance',
  'Thirst Level',
  'Buddy Distance',
  'Water Distance',
  'Health Level',
  'Day Time',
] as const;

export const OUTPUT_LABELS = [
  'Go Towards Food',
  'Eat',
  'Hide',
  'Flee',
  'Idle',
  'Roaming',
  'Go Towards Water',
  'Drink',
  'Suicide',
  'Die',
  'Sex',
  'Alerted',
  'Sleep',
] as const;

export const DEFAULT_INPUTS = [0.45, 0.62, 0.18, 0.75, 0.33, 0.55, 0.48, 0.82, 0.41];

export const SIM_TICK_MS = 55;
