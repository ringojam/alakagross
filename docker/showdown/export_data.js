'use strict';
// Export Showdown data tables for the agent-side compatibility layer and for
// Champions-vs-SV data comparison. Functions (battle callbacks) are dropped by
// JSON serialization; only static data is exported.
//
// Usage: node export_data.js <out_dir>
const fs = require('fs');
const path = require('path');

const root = '/opt/pokemon-showdown';
const { Dex } = require(path.join(root, 'dist/sim/dex'));

const outDir = process.argv[2];
if (!outDir) {
	console.error('usage: export_data.js <out_dir>');
	process.exit(2);
}

const FORMAT_ID = 'gen9championsbssregmd';
const TABLES = ['Pokedex', 'Moves', 'Items', 'Abilities', 'TypeChart', 'FormatsData', 'Learnsets', 'Natures'];

function exportMod(mod) {
	const dex = Dex.mod(mod);
	const data = dex.data;
	const dir = path.join(outDir, mod);
	fs.mkdirSync(dir, { recursive: true });
	for (const table of TABLES) {
		fs.writeFileSync(path.join(dir, `${table.toLowerCase()}.json`), JSON.stringify(data[table]));
	}
	// Same tables laid out the way poke-env's GenData expects its static files
	// (<root>/moves/gen9moves.json, <root>/pokedex/gen9pokedex.json, ...).
	const pe = path.join(dir, 'poke_env');
	for (const sub of ['moves', 'pokedex', 'typechart']) fs.mkdirSync(path.join(pe, sub), { recursive: true });
	fs.writeFileSync(path.join(pe, 'moves', `gen${dex.gen}moves.json`), JSON.stringify(data.Moves));
	fs.writeFileSync(path.join(pe, 'pokedex', `gen${dex.gen}pokedex.json`), JSON.stringify(data.Pokedex));
	fs.writeFileSync(path.join(pe, 'typechart', `gen${dex.gen}typechart.json`), JSON.stringify(data.TypeChart));
	fs.writeFileSync(path.join(pe, 'learnset.json'), JSON.stringify(data.Learnsets));
	// JSON drops functions (basePowerCallback, onTryHit, ...). Record which keys
	// were functions so the agent can tell "variable power" or "has special
	// handling" apart from plain static entries without guessing.
	const callbacks = {};
	for (const table of ['Moves', 'Items', 'Abilities']) {
		const out = {};
		for (const [id, entry] of Object.entries(data[table])) {
			const keys = Object.keys(entry).filter(k => typeof entry[k] === 'function');
			const cond = entry.condition && typeof entry.condition === 'object' ?
				Object.keys(entry.condition).filter(k => typeof entry.condition[k] === 'function').map(k => `condition.${k}`) : [];
			if (keys.length || cond.length) out[id] = [...keys, ...cond];
		}
		callbacks[table.toLowerCase()] = out;
	}
	fs.writeFileSync(path.join(dir, 'callbacks.json'), JSON.stringify(callbacks));
	return { mod, gen: dex.gen, currentMod: dex.currentMod, parentMod: dex.parentMod || null };
}

fs.mkdirSync(outDir, { recursive: true });
const mods = [exportMod('champions'), exportMod('gen9')];

const format = Dex.formats.get(FORMAT_ID, true);
const ruleTable = Dex.formats.getRuleTable(format);
const meta = {
	showdown_commit: fs.readFileSync('/opt/showdown-commit', 'utf8').trim(),
	exported_at: new Date().toISOString(),
	mods,
	format: {
		id: format.id,
		name: format.name,
		exists: format.exists,
		mod: format.mod,
		gameType: format.gameType,
		bestOfDefault: !!format.bestOfDefault,
		ruleset: format.ruleset,
		pickedTeamSize: ruleTable.pickedTeamSize,
		minTeamSize: ruleTable.minTeamSize,
		maxTeamSize: ruleTable.maxTeamSize,
		adjustLevel: ruleTable.adjustLevel,
		adjustLevelDown: ruleTable.adjustLevelDown,
		evLimit: ruleTable.evLimit,
		rules: [...ruleTable.keys()],
	},
};
fs.writeFileSync(path.join(outDir, 'meta.json'), JSON.stringify(meta, null, 2));
console.log(`exported ${mods.map(m => m.mod).join(', ')} to ${outDir}`);
