import type { Readable } from 'node:stream';

export type PayloadInput = Buffer | Uint8Array | ArrayBuffer | string | null | undefined;
export type CompressionFormat = 'none' | 'gzip' | 'zlib' | 'deflate';
export type ChunkWriter = ((chunk: Buffer) => void) | { write(chunk: Buffer): unknown };
export type AsyncChunkWriter =
  | ((chunk: Buffer) => unknown | Promise<unknown>)
  | {
      write(chunk: Buffer): unknown;
      once?(event: string, listener: (...args: unknown[]) => void): unknown;
      removeListener?(event: string, listener: (...args: unknown[]) => void): unknown;
      off?(event: string, listener: (...args: unknown[]) => void): unknown;
    };

export interface TokenCacheStats {
  hits: number;
  misses: number;
  bypassed: number;
  evictions: number;
  entries: number;
  capacity: number;
  hitRate: number;
}

export interface AnalyzeOptions {
  summaryOnly?: boolean;
  compact?: boolean;
  compression?: CompressionFormat;
  compressionLevel?: number;
}

export interface EngineOptions {
  configJson?: Buffer | Uint8Array | ArrayBuffer | string;
  tokenCache?: TokenCache;
  parallelExecutor?: BoundedParallelExecutor;
}

export interface CategoryTokenMap {
  system: number;
  tool: number;
  skill: number;
  file: number;
  tool_call: number;
  tool_result: number;
  message: number;
}

export interface HotSummary {
  schemaVersion: number;
  supported: boolean;
  unsupportedReason: string | null;
  countingMode: string;
  protocol: string | null;
  tokenizer: string;
  detectedHarnesses: string[];
  calibrationFactor: number | null;
  contextWindow: number | null;
  promptTokens: number;
  completionTokens: number | null;
  remainingTokens: number | null;
  windowUsageRate: number | null;
  healthStatus: string | null;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  newInputTokens: number;
  cacheHitRate: number | null;
  reasoningTokens: number | null;
  categoryTokens: number[];
  categoryMap: CategoryTokenMap;
  itemCount: number;
  mediaCount: number;
}

export interface DualAnalysis {
  jsonBytes: Buffer;
  summary: HotSummary;
}

export interface MediaOutcome {
  status: string;
  slot: number | null;
  mediaType: string | null;
  mimeType: string | null;
  data: Buffer | null;
}

export const SCHEMA_VERSION: number;

export class TokenCache {
  constructor(maxEntries?: number);
  stats(): TokenCacheStats;
  clear(): void;
  capacity(): number;
  size(): number;
}

export class BoundedParallelExecutor {
  constructor(maxConcurrentWorkers?: number);
  maxConcurrentWorkers(): number;
  activeWorkers(): number;
}

export interface AnalyzeReadable extends Readable {
  readonly summary: HotSummary | null;
  readonly summaryPromise: Promise<HotSummary>;
}

export class Engine {
  constructor(options?: EngineOptions | string | Buffer);
  hasTokenCache(): boolean;
  protocolIds(): string[];
  analyzeDual(body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): DualAnalysis;
  analyzeJsonBytes(body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): Buffer;
  analyzeJson(body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): string;
  analyzeToWriter(writer: ChunkWriter, body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): number;
  analyzeDualToWriter(writer: ChunkWriter, body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): HotSummary;
  analyzeToWriterAsync(writer: AsyncChunkWriter, body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): Promise<number>;
  analyzeDualToWriterAsync(writer: AsyncChunkWriter, body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): Promise<HotSummary>;
  analyzeStream(body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): AnalyzeReadable;
  analyzeHotSummary(body?: PayloadInput, envelopeJson?: PayloadInput): HotSummary;
  extractMediaBinary(body?: PayloadInput, slot?: number, endpoint?: string): MediaOutcome;
  analyzeDualAsync(body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): Promise<DualAnalysis>;
  analyzeJsonBytesAsync(body?: PayloadInput, envelopeJson?: PayloadInput, options?: AnalyzeOptions): Promise<Buffer>;
  analyzeHotSummaryAsync(body?: PayloadInput, envelopeJson?: PayloadInput): Promise<HotSummary>;
}
