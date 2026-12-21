'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { Readable } = require('node:stream');

function isLinuxMusl() {
  if (fs.existsSync('/etc/alpine-release')) {
    return true;
  }
  try {
    const report = process.report && typeof process.report.getReport === 'function'
      ? process.report.getReport()
      : null;
    if (report && report.header) {
      if (report.header.glibcVersionRuntime) {
        return false;
      }
      if (Array.isArray(report.sharedObjects)) {
        return report.sharedObjects.some((so) => /musl/i.test(so));
      }
      return true;
    }
  } catch {
    // Fall back to gnu if process.report is disabled by runtime flags.
  }
  return false;
}

function resolveRuntimeTriple() {
  const { platform, arch } = process;
  if (platform === 'darwin') {
    return `darwin-${arch}`;
  }
  if (platform === 'win32') {
    return `win32-${arch}-msvc`;
  }
  if (platform === 'linux') {
    return `linux-${arch}-${isLinuxMusl() ? 'musl' : 'gnu'}`;
  }
  return `${platform}-${arch}`;
}

function tryResolveOptionalPkg(triple) {
  try {
    return require.resolve(`spolia-node-${triple}`);
  } catch {
    return null;
  }
}

const runtimeTriple = resolveRuntimeTriple();
const candidates = [
  process.env.SPOLIA_NODE_ADDON_PATH,
  path.join(__dirname, 'prebuilds', runtimeTriple, 'spolia_node.node'),
  path.join(__dirname, 'prebuilds', `${process.platform}-${process.arch}`, 'spolia_node.node'),
  tryResolveOptionalPkg(runtimeTriple),
  path.join(__dirname, 'spolia_node.node'),
  path.join(__dirname, '..', '..', 'target', 'release', 'spolia_node.node'),
  path.join(__dirname, '..', '..', 'target', 'debug', 'spolia_node.node'),
].filter(Boolean);

const addonPath = candidates.find((p) => fs.existsSync(p));
if (!addonPath) {
  throw new Error(
    `Unable to locate spolia_node.node for ${runtimeTriple}. Checked: ${candidates.join(', ')}`
  );
}

const addon = require(addonPath);

class AnalyzeReadable extends Readable {
  constructor(engine, body, envelopeJson, options) {
    super({ highWaterMark: 1024 * 1024 });
    this._resumeChunk = null;
    this._abortedErr = null;
    this.summary = null;

    const writer = (chunk) => {
      if (this._abortedErr) {
        throw this._abortedErr;
      }
      if (this.destroyed) {
        throw new Error('AnalyzeReadable stream destroyed');
      }
      if (this.push(chunk)) {
        return undefined;
      }
      return new Promise((resolve, reject) => {
        this._resumeChunk = { resolve, reject };
      });
    };

    this.summaryPromise = engine
      .analyzeDualToWriterAsync(writer, body, envelopeJson, options)
      .then(
        (summary) => {
          this.summary = summary;
          if (!this.destroyed) {
            this.push(null);
          }
          return summary;
        },
        (err) => {
          if (!this.destroyed) {
            this.destroy(err);
          }
          throw err;
        },
      );
    this.summaryPromise.catch(() => {});
  }

  _read() {
    const pending = this._resumeChunk;
    if (pending !== null) {
      this._resumeChunk = null;
      pending.resolve();
    }
  }

  _destroy(err, callback) {
    this._abortedErr = err || new Error('AnalyzeReadable stream destroyed');
    const pending = this._resumeChunk;
    if (pending !== null) {
      this._resumeChunk = null;
      pending.reject(this._abortedErr);
    }
    callback(err);
  }
}

addon.Engine.prototype.analyzeStream = function analyzeStream(body, envelopeJson, options) {
  this.hasTokenCache();
  return new AnalyzeReadable(this, body, envelopeJson, options);
};
addon.AnalyzeReadable = AnalyzeReadable;

module.exports = addon;
