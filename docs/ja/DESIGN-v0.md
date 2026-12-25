# Erminea 設計書 v0

[English](../DESIGN-v0.md) | 日本語

作成日: 2026-12-18

## 1. 背景：前身の TypeScript サブセット形式検証コンパイラから得た知見

前身の TypeScript サブセット形式検証コンパイラでは「無改造の `tsc --noEmit` 赤波線ゼロ（標準 `.ts` 完全互換）」を掲げ、3 層構造（`managed` / `strict` / `rt`）、Capability 注入、Z3 SMT 証明、単一ビルド変異テスト、C11 / Wasm バックエンドを構築し、リアルタイム音声処理アプリや端末エミュレータで実用性を実証した。その過程で以下の本質的な限界と知見が明確になった。

1. **人間向け構文互換（`tsc` 互換）の重い税金**:
   - 数値幅や借用（`Ref<T>` / `Mut<T>`）を TS の透過エイリアスで表現したため、コンパイラが約 7 万行へ膨張し、値型固定配列 `[N]T` やインプレース要素更新、明示 SIMD 制御に制約が生じた。高速な診断ループ（MCP）を持つ現在の AI にとって、表面構文が TS である必然性はもはや薄い。
2. **「トラップゼロ証明」と「仕様の正しさ」の乖離**:
   - 端末エミュレータやリアルタイム音声処理アプリの開発で実際に発生した P0 バグ（左タブ削除時のアクティブインデックスずれ、入れ子ペイン分割の親矩形ミス、サンプルレート確定前の状態初期化、非同期終了時のセッション上書き）は、すべて型検査と `prove --strict`（配列境界・算術トラップゼロ）を通過したコード上で起きた。
   - 局所的なトラップ回避だけを目標にすると、AI が防御的クランプ（上端のみの丸め等）を挿入してクラッシュを消し、かえって仕様バグを隠蔽する逆転現象が起きる。
3. **C11 経由では届かないハードウェア理論値（SIMD / GPU Compute）**:
   - 構造体レイアウト（AoS / SoA）をロジックと同時に固定し C11 へ落とす方式では、CPU のワイド SIMD（AVX2 / AVX-512 / Wasm SIMD128）と GPU（Vulkan SPIR-V / WebGPU WGSL 共有メモリタイル）を跨いだ大域的なデータ配置変換・閉形式変形・実機 Roofline 追い込みに限界がある。

## 2. 基本アーキテクチャ（二層分離 ＋ 等価・Roofline 閉ループ ＋ マルチ環境ゼロコピー配布）

Erminea は「人間が監査する仕様」と「AI が最適化する物理スケジュール」を完全に分離し、両者を審判（Judge）で結合した上で、単一仕様から 4 系統のゼロコピー実行バンドル（`erminea emit-bundle`）を一括生成する。

```text
  [1. Spec & Protocol 層]  ──(人間が読み書きする唯一の真実: 50〜200行)──┐
     ・リレーショナル表 (table) / 2状態契約 (old -> new)                 │
     ・純粋演算定義 + 浮動小数誤差契約 (exact / ulp / abs_err)          │
     ・非同期 CPU/GPU 時相プロトコル (always / never)                    │
                                                                        ▼
  [2. Schedule & Kernel IR 層] ◄──(MCP ボトルネック＆反例 JSON)── [3. Erminea Judge]
     ・Hot/Cold 分離 / SoA / AoSoA<Lane> / Bitpack                  ・BFS プロトコルモデル検査
     ・GPU Workgroup Shared SRAM タイル / 閉形式変形                ・Bitwuzla (QF_BVFP) タイル同値証明
     ・線形 Typestate トークン (Host <-> GpuInFlight)               ・CPU(.so) / GPU(.spv) 差動検証
            │                                                       ・perf / Vulkan Timestamp Roofline 計測
            ├──► mlir-opt / mlir-translate ──► clang (-march=native)  ──► C11 単一ヘッダ ABI (.o/.h + erminea_rt.h)
            ├──► mlir-opt (--convert-gpu-to-spirv) ──► serialize-spirv ──► Headless Vulkan 1.3 Compute (.spv)
            ├──► mlir-opt / mlir-translate ──► clang (wasm32+simd128) ──► 単体 Wasm SIMD128 (.wasm + _wasm.mjs)
            └──► 2段 Workgroup SRAM 並列縮約 WGSL エミッタ ───────────► Browser WebGPU Compute (_gpu.wgsl + _webgpu.mjs)
```

## 3. 各層の設計詳細

### 3.1 `Spec & Protocol` 層（`erminea-spec`）
- **論理テーブル (`table`)**: 配列添字ではなく不変 ID や論理キーで要素を参照する。物理メモリ配置（AoS / SoA / アライメント）を一切持たない。
- **2 状態関係契約 (`ensures` with `old`)**: 単なる値域チェック（`0 <= idx < len`）ではなく、「削除対象以外の全キーについて `Voices[k] == old(Voices)[k]` が保たれる」「分割前後で面積総和が保存される」「`hitTest(renderX(col)) == col` の往復則が成り立つ」といったドメイン保存則を記述する。
- **浮動小数等価ポリシー (`EquivalencePolicy`)**:
  - `ExactBits`: 整数・ビットマスク・状態遷移向けの完全ビット一致。
  - `MaxUlp(u32)` / `MaxAbsErr { max_abs_err: f64, forbid_nan_inf: bool }`: SIMD ツリー加算やチェビシェフ多項式近似・GPU 閉形式変形を許容しつつ誤差上限を厳格に縛る契約。
- **非同期プロトコル (`protocol`)**: CPU RT スレッド、ワーカー、GPU キュー、世代番号（`epoch`）の有限状態機械を定義し、インプロセス BFS モデル検査器で全到達状態の `always` / `never` とデッドロック不在を数ミリ秒で網羅検証する。

### 3.2 `Schedule & Kernel IR` 層とマルチターゲット出力（`erminea-ir` / `erminea-cli`）
- **物理レイアウト束縛 (`layout binds spec::Table`)**:
  - 1 つの論理テーブルを複数の物理ストレージ（例：48kHz ループ用の 64B 整列 `AoSoA<16>` Hot チャンクと、イベント処理用の Cold メタデータ配列・ビットベクタ）へ分解・束縛できる。
- **線形 Typestate トークン**:
  - 複雑な汎用ライフタイム推論の代わりに、CPU-GPU 共有スロット等の外部資源を「必ず 1 回だけ消費して次状態トークンへ遷移する線形値（`Slot<Free> -> Slot<GpuInFlight(ep)> -> Slot<Free>`）」として検査する。`non_blocking` 関数内でのブロッキング待機命令は IR 型検査で即座に拒否する。
- **4 系統の出力経路（`erminea emit-bundle`）**:
  - **ネイティブ CPU / C11 ABI ゼロコピー**: `func` + `scf` + `vector` + `memref`（`noalias` 付与）から `mlir-opt` -> `mlir-translate --mlir-to-llvmir` -> `clang -O3 -march=native`（`bundle` の既定値は `x86_64` で移植性の高い `-march=x86-64-v3`）で `.o` / `.so` を生成し、単一ヘッダ `erminea_rt.h`（サブ 200ms リンク、`gpu_kernels[num_kernels]` 統一構造）と結合する。Python/Rust ラッパは TCB 削減のため廃止し、C11 ABI または Wasm 経由の FFI に絞る。
  - **ネイティブ GPU（Vulkan 1.3 SPIR-V）**: `gpu.module` + Workgroup 共有 SRAM（奇数ストライド `W + 1` バンク競合回避）から `mlir-opt --convert-gpu-to-spirv` -> `mlir-translate --serialize-spirv` で `.spv` を生成し、`DEVICE_LOCAL` VRAM ＋ `HOST_CACHED` ステージングで実行する。
  - **WebAssembly SIMD128（単体 `.wasm` + ES Module）**: `clang --target=wasm32-unknown-unknown -O3 -msimd128 -nostdlib` により外部インポート `0` の約 2 KB `.wasm` と線形メモリ `TypedArray` ゼロコピービュー（`_wasm.mjs`）を生成する。なお `.wasm` は現在コンピュートカーネルのみをエクスポートし離散 `state`/`action` 構造体を含まないため、`emit_js_state_and_actions` は `_wasm.mjs` に残している。
  - **Browser WebGPU Compute（2 段並列縮約 / 3 パス Scan WGSL ES Module）**: 同一 GPU スケジュールから Stage 1（`main`）＋ Stage 2（`reduce_finalize`）の 2 段 GPU 並列モノイド縮約 WGSL、または 3 パス `scan_wg_local` / `scan_wg_spine` / `scan_wg_scatter`（`_gpu.wgsl`）と、明示的に選択して呼び出す `WebGpuBundle`（`_webgpu.mjs`）を生成する（自動切替 `BrowserAuto` は廃止）。

### 3.3 `Equivalence & Roofline Judge`（`erminea-judge`）
1. **合成的 SMT 同値証明（`Bitwuzla` `QF_BVFP`）**:
   - `BitVec 32` + `Float32` + `Bool` 混在カーネルについて、`Spec` と `Schedule IR` の双方を SMT-LIB2（`QF_BVFP`）へ変換し、整数状態更新の 32-bit 完全一致と浮動小数誤差契約を超える入力が存在しない（`unsat`）ことを証明する。
2. **実機 3 者差動検証（`Spec` vs CPU vs GPU）**:
   - 実シリコン（CPU SIMD・Vulkan `DEVICE_LOCAL` VRAM・WebAssembly SIMD128・WebGPU Dawn/Tint）上で状態更新と縮約出力の一致を検証する。
3. **Roofline 診断フィードバック＆実機オートチューナ**:
   - 実測 FLOPS と実効メモリ帯域（GB/s）、CPU⇔GPU 損益分岐容量を計測し、最適なスケジュールと自動切替閾値を JSON および配布バンドルへ書き出す。

### 3.4 同伴する単一ヘッダ C11 層（`.ctrl.ermn` / `.lens.ermn` / `.model.ermn`）

v0 コアと並行して、コアの TCB（`erminea-ir` / `erminea-judge`）を肥大化させずに実アプリの周辺境界をカバーする 3 つの同伴層を追加している。

- **ホスト制御プレーン（`erminea-ctrl`、`.ctrl.ermn`）**: 直交リージョン・継承ポリシー表・LCA `hold` リソース寿命管理をフリースタンディング C11 単一ヘッダへ落とす（`"smt_verified": false` / `structural_static`）。詳細は [RFC-host-control-hsm.md](RFC-host-control-hsm.md) を参照。
- **実験的有界・商レンズ（`erminea-lens`、`.lens.ermn`）**: 単一の双方向仕様から `parse` / `emit` / `canon` / `eq` の C11 単一ヘッダを生成し、`QF_ABV` で分岐非交差と `quotient` デフォルト受理を証明する。詳細は [RFC-quotient-lens.md](RFC-quotient-lens.md) を参照。
- **実験的クラッシュ復旧・適合性状態モデル（`state_model`、`.model.ermn`）**: `durable` と `volatile` 状態を分離した明示状態 BFS モデル検査器と、全到達遷移を C11 実装に突き合わせるフリースタンディング適合ランナー生成器（`emit-model-c`）を提供する。詳細は [LANGUAGE_GUIDE.md](LANGUAGE_GUIDE.md) §11 を参照。

## 4. 段階的ロードマップ（達成状況）

- **Phase 1（実行・計測骨格）**: テキスト `.mlir` から CPU `.so` / Vulkan 1.3 Headless `.spv` を純 `std`（外部クレート依存ゼロ）でビルド・実行し、Linux `perf_event_open` と `VK_QUERY_TYPE_TIMESTAMP` から Roofline JSON を出力するランナーを実装済み。
- **Phase 2（`Spec` 参照実行＋等価ジャッジ）**: `f32`/`i32`/`u32` 型付き `Spec` インタプリタ、`Bitwuzla` `QF_BVFP` 合成的同値証明、差動ランナーを接続済み。
- **Phase 3（プロトコル検査＋実機オートチューナ）**: 明示状態 BFS モデル検査器と、SMT 事前枝刈り付き CPU/GPU 実機オートチューナ（`erminea autotune`）を統合済み。
- **Phase 4（マルチ環境ゼロコピー配布バンドル）**: `erminea emit-bundle` による C11 単一ヘッダ ABI（SDL3 + PipeWire リアルタイム合成）、単体 Wasm SIMD128（Node/Bun/ブラウザ）、および 2 段並列縮約 / 3 パス Scan WebGPU WGSL（Chrome Dawn + RTX 3080 Ti で Wasm 比最大 36.8 倍）まで一貫検証済み。

## 5. 今後の再検討事項

- **`host_autotune.rs` の合成 C ベンチマーク生成器**: 現在は `--bench-cmd` を渡さない場合に内蔵の合成 C ベンチを自動生成して計測しているが、実アプリ特性との乖離やコード保守コストを踏まえ、`--bench-cmd` 必須化と合成生成器削除を再検討する。
- **`AsyncGpuConvolverSpec`**: 現在は一般の `(protocol ...)` と別に特化型モデル検査パスとして残しているが、汎用 `host_proto` への統合可否・削除可否を再検討する。
- **`_wasm.mjs` の離散 `state`/`action`（`emit_js_state_and_actions`）**: `.wasm` 側が離散アクションもエクスポートするようになった段階で、JS 側への重複コード生成を廃止できるか再検討する。
