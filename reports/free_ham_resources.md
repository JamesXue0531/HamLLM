# HamLLM 免费业余无线电与射频工程语料资源清单 / Free Ham Radio & RF Corpus Resources

> 更新时间：2026-12-06  
> 适用范围：为 HamLLM 的 CPT（继续预训练）、SFT 讲解生成与 RAG/检索增强提供免费、可批量获取的高质量英文与中文资料。  
> **许可分级说明**（对齐 `PLAN.md` §3 规范）：
> - **Tier A（许可最干净，可直接用于开放/商用训练与二次衍生）**：公有领域（Public Domain / 美国联邦政府作品 17 U.S.C. § 105）、CC BY / CC BY-SA、Open Government Licence（加拿大/英国）。
> - **Tier B（免费开放，含非商用或个人使用条款）**：CC BY-NC / CC BY-NC-SA、ITU 免费个人下载出版物、作者免费公开教材、官方规章（未声明 CC）。适合本地研究与非商用实验，规模化商用前需再核对许可。
> - **Tier C（档案馆/历史扫描集合，单篇版权不一）**：Internet Archive / DLARC 历史杂志与手册，需区分公有领域与仍受版权保护的期次；建议仅作本地研究/参考，不公开再分发原文。

---

## 一、官方题库与法规标准（Exam Pools & Regulations）

| 资源名称 | 语言 | 格式 | 许可等级与条款 | 获取地址 | 状态 / 备注 |
| --- | --- | --- | --- | --- | --- |
| **NCVEC 美国 FCC 业余无线电题库**（Tech / General / Extra） | EN | PDF / TXT / DOCX | **Tier A** · 公有领域（Public Domain） | https://www.ncvec.org/ | 仓库已接入部分种子 |
| **美国 47 CFR Part 97**（eCFR 现行法规） | EN | XML / HTML / JSON | **Tier A** · 美国联邦政府作品（无版权） | https://www.ecfr.gov/current/title-47/chapter-I/subchapter-D/part-97 | 仓库已有 `fcc_part97` |
| **加拿大 ISED 业余无线电题库**（Basic & Advanced） | EN / FR | 定界 TXT / PDF | **Tier A** · Open Government Licence – Canada（允许商用，需署名） | https://ised-isde.canada.ca/site/amateur-radio-operator-certificate-services/en/downloads | **强烈推荐**：结构化 TXT，极易直接转 SFT/评测种子 |
| **英国 Ofcom 业余无线电执照条款与指南** | EN | PDF / HTML | **Tier A** · Open Government Licence v3.0 | https://www.ofcom.org.uk/ （许可条款见 https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3 ） | 覆盖 CEPT / Foundation / Intermediate / Full |
| **ITU《无线电规则》（Radio Regulations, 2024 Edition）** | **ZH / EN**（六语） | ZIP (PDF / DOCX) | **Tier B** · ITU 官方免费个人下载 | https://www.itu.int/pub/R-REG-RR-2024 | **极高价值**：中英对照，含 WRC-23 最新频段划分与业余业务条款 |
| **ITU《业余业务与卫星业余业务手册》**（R-HDB-52） | EN | PDF / DOCX | **Tier B** · ITU 官方免费下载 | https://www.itu.int/rec/R-HDB-52 | 权威国际业余无线电综合手册 |
| **CRAC 2025 A/B/C 题库 + 工信部 67/62 号令 + 国务院 672 号令** | **ZH** | PDF / HTML | **Tier B** · 官方公开发布（未声明 CC/PD，禁止公开再分发题库原文） | https://www.crac.org.cn/?p=1287 | 仓库 `data/raw/` 已有 |
| **IARU Region 3 频段规划（亚太区 Band Plan）** | EN | PDF / HTML | **Tier B** · IARU 公开指导文件 | https://www.iaru-r3.org/ | 贴合中国所在三区实际通联频率规划 |

---

## 二、高纯度射频、电路、天线与传播教材（重点补齐“振荡器 / 天线 / 传播”短板）

| 资源名称 | 核心主题 | 格式 | 许可等级与条款 | 获取地址 | 推荐理由 |
| --- | --- | --- | --- | --- | --- |
| **US Navy NEETS**（海军电工电子培训系列，共 24 册） | 直流/交流、晶体管、**振荡器**、调制解调、传输线、**天线与电波传播**、微波、雷达 | 24 个 PDF | **Tier A** · 美国联邦政府作品（Public Domain） | https://archive.org/details/NavalElectricityAndElectronicsTrainingModules | **CPT 首选底座**：零版权障碍，覆盖几乎全部业余无线电底层硬件与电波理论 |
| **US Army FM 24-18 & USMC MCRP 3-40.3B** | 战术 HF/VHF 单信道通信、**野战天线架设与近垂直入射天波（NVIS）** | PDF | **Tier A** · 美国联邦政府作品（Public Domain） | FM 24-18: https://archive.org/details/milmanual-fm-24-18-tactical-single-channel-radio-communications-techni <br> MCRP 3-40.3B: https://www.trngcmd.marines.mil/Portals/207/Docs/TBS/MCRP%203-40.3B%20Radio%20Operators%20Handbook.pdf | 实操极强，与业余 HF 通联/应急通信高度重合 |
| **LLNL NEC-2 官方手册**（Part I 理论 / Part II 代码 / Part III 用户指南） | 矩量法天线数值仿真（NEC-2 卡片语法与电磁理论） | PDF / HTML | **Tier A** · 美国政府资助成果（Public Domain） | https://www.nec2.org/ | 可结合 Python/4NEC2 做“先算后讲”的天线金标准验证 |
| **Steven W. Ellingson — *Electromagnetics*（Vol. 1 & Vol. 2）** | **传输线优先**、电磁场、平面波、波导、**天线辐射**（含 LaTeX 源码与习题集） | PDF / HTML / LaTeX | **Tier A** · **CC BY-SA 4.0**（弗吉尼亚理工出版） | Vol 1: https://doi.org/10.21061/electromagnetics-vol-1 <br> Vol 2: https://doi.org/10.21061/electromagnetics-vol-2 | 含原生 LaTeX 源码，公式零 OCR 噪声 |
| **Tony R. Kuphaldt — *Lessons in Electric Circuits*（6 册）** | DC、AC、半导体、数字电路、实验与参考 | HTML / PDF | **Tier A** · **CC BY**（需署名） | https://www.ibiblio.org/kuphaldt/electricCircuits/ | 已列入 `PLAN.md` §3 |
| **ITU-R P 系列电波传播建议书**（P.533, P.372, P.525, P.526 等） | **HF 电离层预测、无线电噪声、自由空间与绕射损耗**（附官方开源代码） | PDF + C++/Python | **Tier B** · ITU 免费下载（代码见 GitHub） | P.533: https://www.itu.int/pub/R-REC-P.533 <br> P.372: https://www.itu.int/pub/R-REC-P.372 <br> Code: https://github.com/ITU-R-Study-Group-3/ITU-R-HF | 权威传播模型，可直接接入 Python 验证脚本 |
| **Michael Steer — *Microwave and RF Design*（5 卷 + Fundamentals）** | 射频系统、传输线、匹配网络、模块、**Vol. 5 放大器与振荡器** | PDF（6 册） | **Tier B** · **CC BY-NC**（北卡州立大学） | https://repository.lib.ncsu.edu/ （搜索 *Microwave and RF Design*，Vol 1–5） | **直击项目痛点**：第 5 卷专讲放大器与振荡器 |
| **James M. Fiore — 开放电子学教材系列** | *AC Electrical Circuit Analysis*、*Semiconductor Devices*、*Op-Amps* | PDF / ODT / LibreTexts HTML | **Tier B** · **CC BY-NC-SA** | http://www.jimfiore.org/books/ <br> https://eng.libretexts.org/ | 极佳的模拟电路、谐振与偏置讲解语料 |
| **Dr. Marc Lichtman — *PySDR: A Guide to SDR and DSP using Python*** | IQ 采样、FFT、滤波器、调制解调、SDR 实战（含源码） | Markdown / HTML / Python | **Tier B** · **CC BY-NC-SA 4.0** | https://pysdr.org/ <br> https://github.com/777arc/PySDR | 现代 SDR/DSP 黄金语料，纯文本干净无扫描噪声 |
| **Sophocles J. Orfanidis — *Electromagnetic Waves and Antennas*** | 电磁波、传输线、阻抗匹配、S 参数、天线阵（约 1200 页） | 分章 PDF | **Tier B** · 作者免费公开供学习研究 | http://www.ece.rutgers.edu/~orfanidi/ewa/ | 深度天线与匹配理论 |

---

## 三、开放协议规范与现代数字模式文档（Protocols & Digital Modes）

| 资源名称 | 内容范围 | 格式 | 许可等级 | 获取地址 |
| --- | --- | --- | --- | --- |
| **M17 开源数字无线电协议规范** | 开源数字语音/数据协议物理层、链路层、帧结构 | LaTeX / Markdown / PDF | **Tier A** · 开源（GitHub 公开） | https://spec.m17project.org/ <br> https://github.com/M17-Project/M17_spec |
| **WSJT-X / FT4 & FT8 协议文档与论文**（Joe Taylor, K1JT 等） | 弱信号编码、LDPC 纠错、GFSK 调制、同步机制与用户手册 | HTML / PDF / 源码 | **Tier A** · GPLv3（代码与手册） | https://sourceforge.net/projects/wsjt-x/ |
| **GNU Radio Wiki 与官方教程** | SDR 流图、DSP 模块、射频收发机搭建 | MediaWiki / HTML | **Tier A** · 开放社区许可（代码 GPLv3） | https://wiki.gnuradio.org/ |
| **ADIF 日志交换标准规范**（v3.x） | QSO 日志字段、模式枚举、波段定义、ADX XML Schema | HTML / XML / JSON | **Tier A** · 开放行业标准 | https://adif.org/ |
| **APRS 协议参考（v1.0.1 及社区勘误）** | 位置包、遥测、信标、Digipeater 路径、Mic-E 编码 | PDF / Markdown | **Tier B** · 免费公开协议文档 | v1.0.1: https://archive.org/details/APRS_PROTOCOL_REFERENCE_Protocol_Version_1.0.1_2000-08-29 <br> 社区勘误: https://github.com/wb2osz/aprsspec |
| **AX.25 链路层协议规范（v2.2）与 Linux AX25-HOWTO** | 业余分组无线电链路层帧格式、TNC、KISS 协议 | PDF / HTML | **Tier B** · TAPR / TLDP 免费公开 | https://www.tapr.org/pdf/AX25.2.2.pdf <br> https://tldp.org/HOWTO/AX25-HOWTO/ |

---

## 四、中文免费业余无线电资源（针对中文规章与通联实务）

| 资源名称 | 内容范围 | 格式 | 许可等级与说明 | 获取地址 |
| --- | --- | --- | --- | --- |
| **ITU《无线电规则》2024 中文版** | 国际无线电术语、呼号前缀分配、频段划分、干扰处理、业余业务条款 | ZIP (PDF / DOCX) | **Tier B** · ITU 官方免费个人下载 | https://www.itu.int/pub/R-REG-RR-2024 |
| **ON4UN & ON4WW《业余无线电爱好者的道德和操作守则》中文译本** | DX 通联礼仪、竞赛、异频操作（Split）、Q 简语、应急通联（BG1TRP / BH4IWK 译） | PDF | **Tier B** · IARU 推荐，免费非商用教育分发 | https://archive.org/ （搜索书名） / IARU Codes of Conduct 入口 |
| **LNC0831/crac-ham-guide** | 中文业余无线电 A/B 类体系化原理教程、缩写速查、考点解析 | Markdown | **Tier A/B** · GitHub 开源（使用前核对仓库 LICENSE） | https://github.com/LNC0831/crac-ham-guide |
| **HamCQ/Handbook** | 开源《业余无线电爱好者手册》中文社区文档 | Markdown | **Tier A/B** · GitHub 开源（使用前核对仓库 LICENSE） | https://github.com/HamCQ/Handbook |
| **中文 & 英文 Wikipedia 业余无线电专题子集** | 天线、传播、电台、模式、法规与历史词条 | Wikimedia Dump (XML/JSON) | **Tier A** · **CC BY-SA 4.0** | https://dumps.wikimedia.org/ |

---

## 五、互联网档案馆（Internet Archive & DLARC）超大规模历史档案

**DLARC（Digital Library of Amateur Radio and Communications）** 由 ARDC 资助、托管于 Internet Archive（https://archive.org/details/dlarc ），拥有数十万件免费业余无线电文献，且大部分自带 **Text PDF + 预跑好的 OCR 纯文本（`_djvu.txt`）**，均支持通过官方 Metadata API (`https://archive.org/metadata/<identifier>`) 批量爬取。

| Archive.org 集合 / 条目 ID | 规模 | 内容说明 | 许可说明 | 备注 |
| --- | --- | --- | --- | --- |
| **`hamradiomag`** (*Ham Radio Magazine*, 1968–1990) | **269 期 PDF**（4.14 GiB）+ 269 份 `_djvu.txt` | 历史上技术含金量最高的业余无线电硬件/射频工程杂志（振荡器、滤波器、天线、功放、测试仪表） | **Tier C**（历史期刊，本地研究/参考） | **已完成全量下载与校验**：`data/raw/ham_radio_magazine/`（23 个年份目录，269/269 期 PDF，4.14 GiB，字节数 + `%PDF-` + MD5 全量通过，0 失败，耗时 1073.7s） |
| **`73-magazine`** (*73 Magazine*, 1960–2003) | **522 期** | Wayne Green 创办的经典业余无线电 DIY 与射频制作月刊 | **Tier C** | https://archive.org/details/73-magazine |
| **`dlarc-conferences`** | **4,885 项** | TAPR DCC、Microwave Update、QRP 等技术会议论文集 | **Tier C**（含大量开放技术论文） | https://archive.org/details/dlarc-conferences |
| **`dlarc-fcc`** | **3,992 项** | 美国 FCC 历年与业余无线电相关的公开档案（EDOCS） | **Tier A**（美国联邦政府文件） | https://archive.org/details/dlarc-fcc |
| **`navyradiofiles`** | **4,803 项** | 美国海军无线电历史技术资料与手册 | **Tier A/C**（多为政府公版文件） | https://archive.org/details/navyradiofiles |
| **`dlarc-manuals`** / **`dlarc-manuals-catalogs`** | **15,425 + 8,642 项** | 历代业余电台（Kenwood/Icom/Yaesu/Collins/Heathkit 等）操作与维修手册 | **Tier C** | https://archive.org/details/dlarc-manuals |
| **`dlarc-email`**（含 `qrp-l` 3,474 篇、`boatanchors` 3,591 篇） | **15,703 项** | 经典业余无线电邮件列表与 Usenet 技术问答存档 | **Tier C** | https://archive.org/details/dlarc-email |
| **`dlarc-magazines`** | **11,077 项** | 全球各类业余无线电俱乐部与专题期刊合集 | **Tier C** | https://archive.org/details/dlarc-magazines |

---

## 六、针对 HamLLM 的分批采集建议

1. **优先补充 Tier A 干净语料（零版权风险，可安全入库与公开权重）**：
   - **US Navy NEETS（24 册）** + **Steven Ellingson *Electromagnetics*（Vol 1–2，含 LaTeX）** + **ISED 加拿大题库（TXT）** + **NEC-2 官方手册** + **Wikipedia 业余无线电中英子集**。
2. **优先攻克当前评测薄弱项（中国规章 + 振荡器）**：
   - **中国规章**：已有的 CRAC / 工信部 67 号令 + 补充 **ITU《无线电规则》2024 中文版**。
   - **振荡器与模拟射频电路**：**NEETS**（含振荡器/调谐放大器章节）+ **Michael Steer Vol. 5（Amplifiers and Oscillators）** + 已完成下载的 ***Ham Radio Magazine* 1968–1990（269 期）**（该杂志以超硬核 VFO / 晶体振荡器 / 低相噪本振 / 滤波器电路设计闻名）。
3. **关于 `hamradiomag` 的后续文本提取提示**：
   - Internet Archive 同条目下还附带了全部 269 期的预 OCR 文本（`*_djvu.txt`）。如果后续需要做 CPT 语料清洗，既可以用 `scripts/download_ia_hamradiomag.py --include-txt` 一键拉取官方 OCR 文本，也可以对已下载的高清 PDF 用 MinerU / PyMuPDF 重新做更高质量的版面与公式解析。
