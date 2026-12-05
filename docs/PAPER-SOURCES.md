# 论文库来源与校验记录

> 为什么在 `docs/` 而不在 `pdf/`：`pdf/` 被 `.gitignore` 排除（论文本身不进仓库），
> 放在那里的记录跟着一起进不了版本库 —— 2026-12-05 才发现这份校验记录一直只存在于本机。
> 论文文件本身不进仓库，但"这些文件是什么、怎么来的、哈希是多少"必须进。

所有文件均来自可信官方源，逐一下载并校验。下载日期：2026-10-31。

| 文件 | 大小 (bytes) | sha256 | 来源 | 校验方式 |
|---|---|---|---|---|
| `1706.03762v1.pdf` | 2,128,686 | `0a9bff1be3575cf9fe26a4a3d3a9175bc791ecec90de8b9deba4cff75d2b9476` | arxiv.org/pdf/1706.03762v1 | `%%EOF` 完整性 + Defender |
| `1706.03762v7.pdf` | 2,215,244 | `bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697` | arxiv.org/pdf/1706.03762v7 | 与本地独立副本哈希一致 + Defender |
| `1810.04805_BERT.pdf` | 775,166 | `5692a5514787a8c6727b4ff3b726a3385798bc68e12138d1d4af83947e2acf6e` | arxiv.org/pdf/1810.04805 | `%%EOF` 完整性 + Defender |
| `2005.14165_GPT-3.pdf` | 6,768,044 | `97fd272f1fdfc18677462d0292f5fbf26ca86b4d1b485c2dba03269b643a0e83` | arxiv.org/pdf/2005.14165 | 与本地独立副本哈希一致 + Defender |
| `2303.08774_GPT-4.pdf` | 5,245,564 | `c33a66dadca2388d7b172d6293b00dc32b71110c6f38fafe0d41112e61be7774` | arxiv.org/pdf/2303.08774 | 与本地独立副本哈希一致 + Defender |
| `UnderstandingDeepLearning_02_09_26_C.pdf` | 22,344,992 | `f8237d393163900fa8e43210e680a3f987b45ccac7750b372e156fae3df0bf32` | github.com/udlbook/udlbook releases v5.0.3 | **与 GitHub 官方 asset digest 完全一致** + Defender |

## 校验流程

1. **来源可信度**：`arxiv.org` 官方 PDF 接口；`github.com/udlbook/udlbook` 官方 release。
2. **哈希比对**：GitHub API 提供 `asset.digest`（sha256），逐字节比对通过。arXiv 不发布官方哈希，改用「两次独立下载结果一致」交叉验证。
3. **病毒扫描**：`MpCmdRun.exe -Scan -ScanType 3`，全部无威胁。
4. **文件类型**：magic bytes 均为 `%PDF-`，尾部 `%%EOF` 完整。

## 复现方式

```bash
curl -sSL -o 1706.03762v7.pdf https://arxiv.org/pdf/1706.03762v7
curl -sSL -H "Accept: application/octet-stream" \
  -o UnderstandingDeepLearning_02_09_26_C.pdf \
  https://api.github.com/repos/udlbook/udlbook/releases/assets/353219011
sha256sum -c <<'EOF'
f8237d393163900fa8e43210e680a3f987b45ccac7750b372e156fae3df0bf32  UnderstandingDeepLearning_02_09_26_C.pdf
EOF
```

## 国赛备赛补库（2026-12-05）

| 文件 | 大小 (bytes) | sha256 | 来源 | 校验方式 |
|---|---|---|---|---|
| `2004.05150_Longformer.pdf` | 539,211 | `053756b54e2d3462d4690b3aed489c962f17df7c3531865e47374c4a651f526c` | arxiv.org/pdf/2004.05150 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |
| `2104.09864_RoFormer.pdf` | 599,289 | `e9a481fbe1c8a20b7b1fa566b13102a1896c7829fa9a8b4c80528452a5ddaf79` | arxiv.org/pdf/2104.09864 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |

| 文件 | 大小 (bytes) | sha256 | 来源 | 校验方式 |
|---|---|---|---|---|
| `1910.10683_T5.pdf` | 1,190,021 | `ad07e47cedf437a4156419ce5d3076e08a3e59bbfd6dac7cc53df1009cdcbe7f` | arxiv.org/pdf/1910.10683 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |
| `2007.14062_BigBird.pdf` | 1,153,823 | `9dc448464532d61f084de6a224b84acf3b421142e05a40ebfb982b4eca5834a2` | arxiv.org/pdf/2007.14062 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |
| `2205.14135_FlashAttention.pdf` | 2,630,825 | `ca7f9fda10b90fc05dd291a3accc85e9c1a4a860b99b31928dab03ed3fcb14e4` | arxiv.org/pdf/2205.14135 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |
| `2302.13971_LLaMA.pdf` | 726,566 | `2e663675ae36ad12adb2f5a05281bac2747ecf8d23d92bedd9f937a89fee7136` | arxiv.org/pdf/2302.13971 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |
| `2305.13245_GQA.pdf` | 269,116 | `ba9094fe73db9bf515d47ae8b2d502fee9d8a6c7b1327e197ddb160f4c63b94a` | arxiv.org/pdf/2305.13245 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |
| `2307.09288_Llama2.pdf` | 13,661,300 | `1df284ce95f783002074bfe8f21d47c646b396ceb1736ea3ec0ea212fc070d91` | arxiv.org/pdf/2307.09288 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |
| `2309.06180_vLLM-PagedAttention.pdf` | 1,459,631 | `55b3b324d779a67c59dac2519445e3b07c14e6ff5c656fadb47a3d7b5997469e` | arxiv.org/pdf/2309.06180 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |
| `1512.03385_ResNet.pdf` | 819,383 | `1e0651b6810ecba34a3dbc5b5b0209226f889004607c1f203540a48d64e5a93a` | arxiv.org/pdf/1512.03385 | 两次独立下载哈希一致 + Defender + `%%EOF` 完整性 |

## 官方测试用例扫描件（`1706.03762v1_scan.pdf`）

| 项 | 值 |
|---|---|
| 页数 | 15 |
| 文字层 | **0 个字符**（每页一张位图，15 张） |
| 大小 | 5,165,647 字节 |
| sha256 | `224e4915e73260b1a19db550d5bb79e5d24ecefce1a8d49915809cef012fe6d2` |

**用途**：对应国赛「3.5 测试用例兼容性」里点名的 `1706.03762v1_img.pdf` ——
即同一篇论文 v1 的**无文字层**版本，用来验证扫描件 OCR 链路。

**来源状态：待确认。** 这份文件不是从 arXiv 官方接口取得的（arXiv 不提供渲染版），
也无法与组委会分发的 `v1_img.pdf` 做字节比对 —— 因此**没有**来源可信度与官方哈希这两项证据，
按项目标准只能算"未通过完整四查"。它与 `1706.03762v1.pdf` 是否逐页同源如图所示
（15 页对 15 页、每页一整图），可用肉眼与解析结果对照，但不构成字节级证明。

