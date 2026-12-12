import path from 'path';
import { fileURLToPath } from 'url';
import {
  assertSourcesExist,
  createAtomicPackWriter,
  extractLayerAlpha,
  hasNativeAlpha,
  loadRequiredPng,
} from '../rigkit/index.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..');

const REQUIRED_SHEETS = [
  'master_front.png',
  'sheet_clean_body.png',
  'sheet_arms.png',
  'sheet_wings_back.png',
  'sheet_back_hair_braids.png',
  'sheet_skirt_back.png',
  'sheet_skirt_front.png',
  'sheet_waist_ribbon.png',
  'sheet_face_clean.png',
  'sheet_front_hair.png',
  'expr_happy_open.png',
  'expr_pout_starry.png',
];

const SRC_DIR = process.env.IDUNN_SRC_DIR || path.join(REPO_ROOT, 'assets-src', 'idunn');
const TARGET_DIR = path.join(REPO_ROOT, 'public', 'characters', 'idunn');

/**
 * Safe non-destructive validation entrypoint for the standalone Idunn character pack.
 * Validates all 12 Nano Banana 3 native-RGBA sheets BEFORE touching public/characters/idunn/.
 */
assertSourcesExist(SRC_DIR, REQUIRED_SHEETS);

for (const sheet of REQUIRED_SHEETS) {
  const png = loadRequiredPng(SRC_DIR, sheet, 864, 1152);
  extractLayerAlpha(png, { label: sheet, mode: 'native' });
  if (!hasNativeAlpha(png)) {
    throw new Error(`Expected native RGBA transparency in ${sheet}`);
  }
}

console.log(`Validated ${REQUIRED_SHEETS.length} NB3 native-RGBA source sheets in ${SRC_DIR} (864x1152).`);
console.log(`Target standalone character pack directory: ${TARGET_DIR}`);
console.log('Atomic writer ready:', typeof createAtomicPackWriter === 'function');
