# Architecture Decision Records

このディレクトリは、本研究の設計上の決定を時系列で記録する。

## 方針

- 1 決定 = 1 ファイル。`NNNN-短い決定内容.md`
- 決定を**変えるときは既存 ADR を書き換えず**、新しい ADR を追加して古い方の Status を `Superseded by ADR-NNNN` にする
- 「なぜそうしなかったか」を必ず残す。採用理由より却下理由のほうが後から価値が出る
- 未決定のまま進める事項は Status を `Proposed` / `Deferred` にして残す

## Status 一覧

| ADR | 決定 | Status |
|-----|------|--------|
| [0001](0001-j-collection-only.md) | 対象を J コレクションのみとする | Accepted |
| [0002](0002-phase-split-ntcir1-first.md) | Phase 1 は NTCIR-1 単独で行う | Accepted |
| [0003](0003-model-pair.md) | tohoku-bert-v3 と unsup-simcse-ja-base を対象とする | Accepted |
| [0004](0004-truncate-512.md) | 入力長は 512 トークン truncate で統一 | Accepted |
| [0005](0005-not-bound-by-original-protocol.md) | 元タスクの実施手順に忠実である必要はない | Superseded in part by 0011 |
| [0006](0006-phase1-output-definition.md) | Phase 1 の出力は層別性能とランダム次元の分散 | Accepted |
| [0007](0007-evaluation-scope.md) | 全 332,918 件を検索対象とし、未判定は非適合として数える | Accepted |
| [0008](0008-text-construction.md) | 文書は TITL→ABST→KYWD、クエリは DESCRIPTION | Superseded in part by 0011 |
| [0009](0009-document-set-ntc1-j1.md) | 文書集合は `mlir/ntc1-j1` (332,918件) を用いる | Accepted |
| [0010](0010-ndcg-gain-scheme.md) | nDCG の利得は線形の A=2, B=1, C=0 | Superseded in part by 0011 |
| [0011](0011-follow-transfer1-protocol.md) | NTCIR-17 Transfer-1 のプロトコルに準拠する | Accepted |
| [0012](0012-bm25-baseline.md) | BM25 は Transfer-1 の指定構成 (PyTerrier + SudachiPy) で再現 | Accepted |
| [0013](0013-metrics.md) | nDCG / Precision / Recall を k = 1000, 10, 1 で報告 | Accepted |
| [0014](0014-normalization.md) | 層ごとの L2 正規化を次元選択の後に適用し、有無を実験軸とする | Superseded in part by 0035, 0037 |
| [0015](0015-pooled-cache-only.md) | 全件のプーリング済みキャッシュのみを作る | Accepted |
| [0016](0016-hidden-states-domain-model.md) | 隠れ状態を domain model とし、層と次元の選択を独立させる | Accepted |
| [0017](0017-vector-construction-concatenation.md) | ベクトルの作り方は連結から始める | Accepted |
| [0018](0018-tensor-on-gpu.md) | PyTorch テンソルで保持し、キャッシュ全体を GPU に載せる | Accepted |
| [0019](0019-layer-combinations.md) | 層の組み合わせは 2 層以上の全通りを試す | Accepted |
| [0020](0020-layer-inspector-viewer.md) | 層ごとの検索結果を読むビューアを Streamlit で作る | Superseded in part by 0021 |
| [0021](0021-split-build-and-view.md) | ビューアを結果ファイルの作成と表示に分け、表示側を軽い環境で動かす | Accepted |
| [0022](0022-bm25-organizer-notebooks-in-docker.md) | BM25 は組織者のノートブックを当時のバージョンで固定した Docker で実行 | Accepted |
| [0023](0023-evaluate-bm25-run-as-layer-records.md) | BM25 の run を層と同じ定義で評価し、同じ形の記録として run の隣に置く | Accepted |
| [0024](0024-sandbox-analysis-layout.md) | 分析のスクリプトと図は sandbox/analysis/ に分析ごとに置き、共通の部品は作らない | Superseded in part by 0029 |
| [0025](0025-tf-per-token-run-and-generic-run-evaluation.md) | TF ÷ トークン数 の run を BM25 と同じインデックスから作り、run の評価は置き場所から model_id を導く | Accepted |
| [0026](0026-read-ntcir2-as-same-collection.md) | NTCIR-2 を NTCIR-1 と同じ Collection の形で読み、記録とキャッシュをコレクションごとに分ける | Superseded in part by 0035 |
| [0027](0027-dapt-on-ntcir1-documents.md) | NTCIR-1 の文書で tohoku-bert に MLM の追加事前学習を行い、主成分の除去の効果が保たれるかを見る | Superseded in part by 0028 |
| [0028](0028-cache-dapt-training-split.md) | DAPT の学習データも分割・トークン化した状態でキャッシュし、隠すのは学習中に専用の乱数で行う | Accepted |
| [0029](0029-pca-analysis-in-src.md) | 主成分の分析は src/pca/ に置き、結果は results/pca_analysis/ に分析・コレクション・モデルごとに置く | Superseded in part by 0032, 0035 |
| [0030](0030-document-length-and-pcs.md) | 文書長と主成分の関係を、NTCIR-2 の 3 つのグループで主成分得点との r² と散布図で見る | Accepted |
| [0031](0031-particle-ratio-and-pcs.md) | 助詞・助動詞の割合と主成分の関係を、ほぼ全文書に含まれる語に絞って主成分得点との r² と散布図で見る | Superseded in part by 0033 |
| [0032](0032-pca-analysis-common.md) | 分析をまたいで使う道具は src/pca/analysis/common/ に置き、src/pca/core/ は主成分の推定・得点・除去だけにする | Accepted |
| [0033](0033-pos-ratio-and-pcs.md) | 品詞の大分類の割合も主成分得点との r² と散布図で見ることにし、分析の名前を pos_ratio にする | Accepted |
| [0034](0034-reproduce-dpr-x-tt.md) | 組織者の DPR_X_TT を CLS と mean の 2 通りで学習し直し、主成分の除去を全層に当てる | Superseded in part by 0035 |
| [0035](0035-pooling-and-inner-product-in-pipeline.md) | プーリングと内積を選べるようにし、キャッシュと記録はモデルの下にプーリングごとに分ける | Accepted |
| [0036](0036-dpr-training.md) | DPR の学習データは mMARCO の三つ組から作り、Tevatron の既定値で GPU 1 枚で学習する | Accepted |
| [0037](0037-cluster-wise-dimension-selection.md) | 隠れ状態を z スコアに直し、文書のクラスタごとに選んだ (層, 次元) で文書ごとのベクトルを組み立てて検索する | Accepted |
| [0038](0038-neighbourhood-check.md) | 文書の近傍の近さを乱数データと比べ、シルエット係数では見えない局所的なまとまりがあるかを確かめる | Accepted |
| [0039](0039-module-swap.md) | 生の xlm-roberta-large に DPR の Attention・FFN・埋め込みを移植し、FT の利得がどの部品にあるかを測る | Accepted |
| [0040](0040-unstandardized-ratios.md) | 移植で取り戻せた割合を、標準化なしでも求める | Accepted |
| [0041](0041-layerwise-module-swap.md) | Attention と FFN を 1 層ずつ移植し、FT の利得がどの層にあるかを測る | Accepted |
| [0042](0042-module-response-to-pos.md) | 品詞を 1 か所置き換えた文書で、FT 前後の各層の Attention ヘッドと FFN の反応の変化を測る | Superseded in part by 0043, 0047 |
| [0043](0043-fixed-substitution-candidates.md) | 置き換えの候補を、格助詞と接続詞は固定の 8 語にし、接続詞は文の頭のものに限る | Superseded in part by 0044, 0046 |
| [0044](0044-noun-vocabulary-from-whole-collection.md) | 名詞の置き換え先の語彙を文書集合全体で数え、使う文書はシードで並べ替えて先頭から選ぶ | Accepted |
| [0045](0045-cell-swap-by-pos-response.md) | FT で品詞への反応が変わったヘッドと FFN を生のモデルに移植し、NTCIR-2 の検索性能を測る | Accepted |
| [0046](0046-sentence-start-with-periods.md) | 接続詞の文の頭の判定に、「.」と「．」の直後も加える | Accepted |
| [0047](0047-search-with-broken-documents.md) | 品詞・統語を壊した文書で、FT 前後の内部の反応と DPR の検索性能を測る | Accepted |
| [0048](0048-sentence-structure-dataset.md) | 文構造だけが違う 2 文を選ばせるデータセットを作り、検索用の FT で文構造を区別できるようになったかを測る | Accepted |
| [0049](0049-sentence-structure-scoring.md) | 文構造のデータセットを 5 モデルで採点し、間違え方を語順の組み合わせで見る | Accepted |
| [0050](0050-opposite-questions.md) | 関係を逆に聞く質問を足し、質問の関係まで読んで文を選んでいるかを測る | Accepted |
| [0051](0051-hit-at-k.md) | 文構造のデータセットの結果に、Hit@1 と Hit@2 を足す | Accepted |
