# データセット選定

| 候補 | 入手情報 | 選定理由 |
| --- | --- | --- |
| [Phishing and Legitimate Websites Dataset v2](https://zenodo.org/records/23477065) | Zenodo 23477065。配布元表示は CC BY 4.0。CSV 60,000 URL、保存画像 21,311 件。対象 ZIP は 4,476,190,126 バイト、MD5 は `6177616951de95ee82a3aa30f4970ada`。 | 最初に検証する。両クラスの保存画像があり、単一の配布アーカイブでバージョンとチェックサムを固定できる。PhishTank と Tranco の収集元の差がある。 |
| [Phishpedia](https://www.usenix.org/conference/usenixsecurity21/presentation/lin) と [PhishIntention](https://www.usenix.org/conference/usenixsecurity22/presentation/liu-ruofan) | 参照ブランドや評価用の保存資料。PhishIntention の原評価には確認のための操作を含む。 | 先行研究と比較する候補。今回の入力条件で再利用するには、配布形式・対応関係・利用条件を個別に確認する必要がある。 |
| [PhishingEval](https://github.com/Fujiaoji/PhishingEval) | APWG の画像・HTML と正規サンプルを別に提供。[成果物付録](https://www.usenix.org/sites/default/files/sec25_artifact_proceedings_interior.pdf#page=296) では APWG 由来の元 URL を公開しないと説明。 | URL 全体と画像のペアという今回の要件に制限がある。 |
| [Phish360](https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/) | 10,748 件。URL、HTML、画像の対応と多言語の情報がある。原データの取得リンクはフォーム。 | 有望。画像を含む原データの取得はフォーム入力を伴うためこの時点では見送る。 |
| [ScamWeb](https://huggingface.co/datasets/kirco567/ScamWeb-Dataset) | URL・画像・正解・詐欺種別・根拠領域。提供者の注釈等は CC BY 4.0、第三者の媒体は元の権利に従う。 | 偽通販とフィッシングを区別できる。画像の配布規模が大きく、要旨と配布版の件数・種別の境界を確認して使う必要がある。 |
| [ScamFerret](https://github.com/ScamFerret/artifact) | 論文の公開成果物。日本語、英語、ドイツ語の通販サンプルを含む。最初の版のスクリーンショットは種別・言語・クラスあたり 20 件。 | 日本語の偽通販を補足検証する候補。フィッシング一般の性能測定と別の課題。 |

配布元のライセンス表記にかかわらず、第三者のページ画像は再配布せず、記事の図には集計のみを使う。対象ページの URL はローカルの実験入力として扱う。
