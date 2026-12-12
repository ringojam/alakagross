'use strict';
// Local training server configuration for alakagross.
// Loaded on top of config/config-example.js defaults (Showdown merges them).
// Design goals: no public exposure, no outbound login-server traffic,
// no throttling for automated local battles.

exports.port = 8000;
exports.bindaddress = '0.0.0.0'; // inside the container network only; compose does not publish it

// Never contact the official login server. Guests use `/trn name,0,` with an
// empty assertion, which `noguestsecurity` accepts locally.
exports.loginserver = 'http://127.0.0.1:1/';
exports.noguestsecurity = true;
exports.nothrottle = true;
exports.noipchecks = true;

// Disable admin backdoor / console / REPL.
exports.backdoor = false;
exports.consoleips = [];
exports.repl = false;

exports.crashguard = true;
exports.logchallenges = false;
exports.reportbattles = false;
exports.reportbattlejoins = false;
exports.autosavereplays = false;

// Keep users around long enough for long benchmark runs.
exports.inactiveuserthreshold = 1000 * 60 * 60 * 6;

exports.subprocesses = {
	network: 0,
	simulator: Number(process.env.SHOWDOWN_SIMULATOR_PROCESSES || 4),
	validator: 1,
	verifier: 0,
	localartemis: 0,
	remoteartemis: 0,
	friends: 0,
	chatdb: 0,
};
