---
permalink: /
title: ""
excerpt: ""
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

{% if site.google_scholar_stats_use_cdn %}
{% assign gsDataBaseUrl = "https://cdn.jsdelivr.net/gh/" | append: site.repository | append: "@" %}
{% else %}
{% assign gsDataBaseUrl = "https://raw.githubusercontent.com/" | append: site.repository | append: "/" %}
{% endif %}
{% assign url = gsDataBaseUrl | append: "google-scholar-stats/gs_data_shieldsio.json" %}

<span class='anchor' id='about-me'></span>

---

**Jinheon Baek (백진헌)** (jinheon.baek \[at] kaist \[dot] ac \[dot] kr), and here is my [CV (Curriculum Vitae)](/assets/files/cv.pdf)

---

**I am a Research Fellow (Postdoctoral)** from LLM Innovation Research Center (InnoCORE) with Information & Electronics Research Institute at KAIST, where I am working with Prof. [Sung Ju Hwang](http://www.sungjuhwang.com/) and his research group [(MLAI Lab)](https://www.mlai-kaist.com/). Before that, I received a Ph.D. degree in Artificial Intelligence at KAIST in 2026, and an M.S. degree in Artificial Intelligence at KAIST in 2022, advised by Prof. [Sung Ju Hwang](http://www.sungjuhwang.com/). Prior to studying at KAIST, I earned my B.S. degree in Computer Science and Engineering at Korea University in 2020, where I studied machine learning under the guidance of Prof. [Jaewoo Kang](https://dmis.korea.ac.kr/jaewoo-kang-p-i). 

Previously, I worked as a research intern at **Google DeepMind (Gemini)** in 2024, as a research intern at **IBM Research** in 2024, as a research intern at **Microsoft Research** in 2023, and as an applied scientist II intern at **Amazon (Alexa AI)** in 2022, collaborating with wonderful mentors.

**My primary research interest** lies in machine learning for language and knowledge, with the goal of building AI systems that are both reliable and agentic. My work spans two axes: knowledge, where I contextualize models with what the world already knows, and discovery, where I build models that pursue what they do not yet know. If interested, you may refer to my [Recent Talk](/assets/files/talk.pdf) (KAIST AI Colloquium, 2026), [Ph.D. Dissertation](/assets/files/phd_thesis.pdf), [Defense Slides](/assets/files/defense_slides.pdf), and earlier [Research Statement (updated Apr 2024)](/assets/files/rs.pdf).

If you are interested in or find alignment with my research, feel free to reach out for a coffee chat or potential collaboration. I am open to a conversation when timing works out ([see my availability here](https://calendar.google.com/calendar/u/0/embed?src=jinheon.baek@gmail.com&mode=week)).

# 📝 Publications 

(\* denotes the equal contribution; † denotes the equal advising)

- [RunningTab: Direct Workspace Interaction with Environment-Side Tabs](https://arxiv.org/abs/2610.10444) \\
**Jinheon Baek**, Soyeong Jeong, Yumin Choi, Dongsu Han, and Sung Ju Hwang \\
arXiv preprint

- [OmniRetrieval: Unified Retrieval across Heterogeneous Knowledge Sources](https://arxiv.org/abs/2605.29250) \\
**Jinheon Baek**, Soyeong Jeong, Sangwoo Park, Woongyeong Yeo, Minki Kang, Patara Trirat, Heejun Lee, and Sung Ju Hwang \\
arXiv preprint

- [EvoDuet: Bilevel Co-Evolution of Web Searching and Task Solving for Scientific Discovery](https://arxiv.org/abs/2609.40340) \\
Young-Jun Lee, **Jinheon Baek**\*, Soyeong Jeong\*, Minki Kang\*, Seungyeon Jwa, Jonghyun Choi, Seungho Han, and Dongyeop Kang \\
arXiv preprint

- [Don't Just Trust Your Memory: Evidence-Linked Memory Reduces Memory-Induced Degradation in LLM Agents](https://arxiv.org/abs/2611.14320) \\
Yukyeong Lee\*, Yumin Choi\*, **Jinheon Baek<sup>†</sup>**, and Sung Ju Hwang<sup>†</sup> \\
arXiv preprint

- [Grounded Policy Learning for Computer Use Agents](https://arxiv.org/abs/2612.04357) \\
Hyunseo Yang\*, Byungwoo Jeon\*, **Jinheon Baek<sup>†</sup>**, and Jinwoo Shin<sup>†</sup> \\
arXiv preprint

- [Knowing When Thinking Is Not Enough: Teaching Small Reasoning Models to Reason Beyond Their Parametric Knowledge](https://arxiv.org/abs/2609.34327) \\
Chanuk Lee, Minki Kang, Sangwoo Park, Woongyeong Yeo, **Jinheon Baek<sup>†</sup>**, and Sung Ju Hwang<sup>†</sup> \\
arXiv preprint

- [Predicting Conformational Changes Induced by Biomolecular Interactions](https://doi.org/10.64898/2026.10.26.760299) \\
Yeongnam Bae, **Jinheon Baek**, ..., Hyeongwoo Kim, ..., Woo Youn Kim, et al. \\
bioRxiv preprint

- [Lost in Recovery: Demystifying Recovery Behavior of Computer-Use Agents via Goal-Oriented Action Replay](https://arxiv.org/abs/2610.27954) \\
Byeonghun Bang\*, Sangwoo Park\*, **Jinheon Baek**, Kangsan Kim, Youngwan Lee, and Sung Ju Hwang \\
arXiv preprint

- [Let Agents Design How They Search: Automatic Interface Optimization for Agentic Search](https://arxiv.org/abs/2610.29250) \\
Sangjune An\*, Jaeyoon Jung\*, Yumin Choi\*, **Jinheon Baek**, Junmo Cho, Sung Ju Hwang, and Hae Beom Lee \\
arXiv preprint

- [Bayesian Model Discovery with Language Models: Closing the Loop between Hypotheses and Experiments](https://arxiv.org/abs/2610.25747) \\
JooKyung Yuh, Byungmin Park, Eunseo Choi, **Jinheon Baek**, Junmo Cho, Kyu Hyun Choi, Sung Ju Hwang, Kyong Hwan Jin<sup>†</sup>, and Hae Beom Lee<sup>†</sup> \\
arXiv preprint

- [TIDE: Proactive Multi-Problem Discovery via Template-Guided Iteration](https://arxiv.org/abs/2606.04743) \\
Soyeong Jeong, **Jinheon Baek**, Minki Kang, and Sung Ju Hwang \\
arXiv preprint

- [MemRefine: LLM-Guided Compression for Long-Term Agent Memory](https://arxiv.org/abs/2606.13177) \\
Minjae Kim, **Jinheon Baek**, Soyeong Jeong, and Sung Ju Hwang \\
arXiv preprint

- [On the Limits and Opportunities of AI Reviewers: Reviewing the Reviews of Nature-Family Papers with 45 Expert Scientists](https://arxiv.org/abs/2605.20668) \\
Seungone Kim, Dongkeun Yoon, Kiril Gashteovski, Juyoung Suk, **Jinheon Baek**, Pranjal Aggarwal, Ian Wu, ..., Carolin Lawrence, Xiang Yue, Alice Oh, Akari Asai, Sean Welleck, and Graham Neubig \\
arXiv preprint

- [Chain of Retrieval: Multi-Aspect Iterative Search Expansion and Post-Order Search Aggregation for Full Paper Retrieval](https://arxiv.org/abs/2507.10057) \\
Sangwoo Park, **Jinheon Baek**, Soyeong Jeong, and Sung Ju Hwang \\
arXiv preprint

- [Surprising Success, Repeated Failure: Entropy-Guided Credit Assignment for Exploration in LLM Reasoning](https://arxiv.org/abs/2609.33781) \\
Woongyeong Yeo, Minki Kang, Chanuk Lee, Sangwoo Park, **Jinheon Baek<sup>†</sup>**, and Sung Ju Hwang<sup>†</sup> \\
International Conference on Learning Representations **(ICLR), 2027**

- [Principia: Test-Time Hypotheses to Principle Construction for Scientific Discovery](https://arxiv.org/abs/2610.32195) \\
Dongki Kim\*, Sangwoo Park\*, **Jinheon Baek**, Soyeong Jeong, and Sung Ju Hwang \\
International Conference on Learning Representations **(ICLR), 2027**

- [It Takes Two: Complementary Self-Distillation for Contextual Integrity in LLMs](https://arxiv.org/abs/2605.20258) \\
Sangwoo Park\*, Woongyeong Yeo\*, Seanie Lee, Yumin Choi, Hyomin Lee, Kangsan Kim, **Jinheon Baek<sup>†</sup>**, Seong Joon Oh<sup>†</sup>, and Sung Ju Hwang<sup>†</sup> \\
Conference on Neural Information Processing Systems **(NeurIPS), 2026**

- [PREPING: Zero-Task Agent Memory Construction via Self-Practice](https://arxiv.org/abs/2605.13880) \\
Yumin Choi, Sangwoo Park, Minki Kang, **Jinheon Baek<sup>†</sup>**, and Sung Ju Hwang<sup>†</sup> \\
Conference on Neural Information Processing Systems **(NeurIPS), 2026**

- [Rethinking Reward Models for Multi-Domain Test-Time Scaling](https://arxiv.org/abs/2510.00492) \\
Dong Bok Lee\*, Seanie Lee\*, Sangwoo Park, Minki Kang, **Jinheon Baek**, ..., Jinyu Wang, Jingjing Fu, Sung Ju Hwang, Jiang Bian, and Lei Song \\
Transactions on Machine Learning Research **(TMLR)**, 2026

- [UniversalRAG: Retrieval-Augmented Generation over Corpora of Diverse Modalities and Granularities](https://arxiv.org/abs/2504.20734) \\
Woongyeong Yeo\*, Kangsan Kim\*, Soyeong Jeong, **Jinheon Baek<sup>†</sup>**, and Sung Ju Hwang<sup>†</sup> \\
Annual Meeting of the Association for Computational Linguistics **(ACL), 2026** **(Oral Presentation)**

- [Multimodal Prompt Optimization: Why Not Leverage Multiple Modalities for MLLMs](https://arxiv.org/abs/2510.09201) \\
Yumin Choi\*, Dongki Kim\*, **Jinheon Baek<sup>†</sup>**, and Sung Ju Hwang<sup>†</sup> \\
International Conference on Learning Representations **(ICLR), 2026** 

- [Paper2Code: Automating Code Generation from Scientific Papers in Machine Learning](https://arxiv.org/abs/2504.17192) \\
Minju Seo, **Jinheon Baek<sup>†</sup>**, Seongyun Lee, and Sung Ju Hwang<sup>†</sup> \\
International Conference on Learning Representations **(ICLR), 2026** \\
Deep Learning for Code Workshop at NeurIPS **(DL4C @ NeurIPS), 2025**

- [Unified Multimodal Interleaved Document Representation for Retrieval](https://arxiv.org/abs/2410.02729) \\
Jaewoo Lee\*, Joonho Ko\*, **Jinheon Baek**\*, Soyeong Jeong, and Sung Ju Hwang \\
Findings of the European Chapter of the Association for Computational Linguistics **(EACL Findings), 2026** \\
Vector Databases Workshop at ICML **(VecDB @ ICML), 2025**

- [Beyond Parameters: Contextualizing Foundation Models with Universal Retrieval and Verification](/assets/files/phd_thesis.pdf) \\
**Jinheon Baek** \\
**Ph.D. Thesis**, KAIST, 2026

- [System Prompt Optimization with Meta-Learning](https://www.arxiv.org/abs/2505.09666) \\
Yumin Choi\*, **Jinheon Baek**\*, and Sung Ju Hwang \\
Conference on Neural Information Processing Systems **(NeurIPS), 2025**

- [Database-Augmented Query Representation for Information Retrieval](https://arxiv.org/abs/2406.16013) \\
Soyeong Jeong, **Jinheon Baek**, Sukmin Cho, Sung Ju Hwang, and Jong C. Park \\
Conference on Empirical Methods in Natural Language Processing **(EMNLP), 2025** **(Oral Presentation)**

- [Sketch-of-Thought: Efficient LLM Reasoning with Adaptive Cognitive-Inspired Sketching](https://arxiv.org/abs/2503.05179) \\
Simon A. Aytes, **Jinheon Baek**, and Sung Ju Hwang \\
Conference on Empirical Methods in Natural Language Processing **(EMNLP), 2025** \\
**🏆 8th Most Influential EMNLP Paper** ([Paper Digest](https://www.paperdigest.org/2026/03/most-influential-emnlp-papers-2026-03-version/), 2026.03)

- [Efficient Real-time Refinement of Language Model Text Generation](https://arxiv.org/abs/2501.07824) \\
Joonho Ko, **Jinheon Baek**, and Sung Ju Hwang \\
Conference on Empirical Methods in Natural Language Processing **(EMNLP), 2025**

- [CaMMT: Benchmarking Culturally Aware Multimodal Machine Translation](https://arxiv.org/abs/2505.24456) \\
Emilio Villa-Cueva, Sholpan Bolatzhanova, Diana Turmakhan, Kareem Elzeky, ..., **Jinheon Baek**, ..., Soyeong Jeong, ..., Injy Hamed, Atnafu Lambebo Tonja, and Thamar Solorio \\
Findings of Empirical Methods in Natural Language Processing **(EMNLP Findings), 2025**

- [Efficient Long Context Language Model Retrieval with Compression](https://arxiv.org/abs/2412.18232) \\
Minju Seo, **Jinheon Baek**, Seongyun Lee, and Sung Ju Hwang \\
Annual Meeting of the Association for Computational Linguistics **(ACL), 2025**

- [Revisiting In-Context Learning with Long Context Language Models](https://arxiv.org/abs/2412.16926) \\
**Jinheon Baek**, Sun Jae Lee, Prakhar Gupta, Geunseob Oh, Siddharth Dalmia, and Prateek Kolhar \\
Findings of the Association for Computational Linguistics **(ACL Findings), 2025**

- [Knowledge Base Construction for Knowledge-Augmented Text-to-SQL](https://arxiv.org/abs/2505.22096) \\
**Jinheon Baek**, Horst Samulowitz, Oktie Hassanzadeh, Dharmashankar Subramanian, Sola Shirai, Alfio Gliozzo, and Debarun Bhattacharjya \\
Findings of the Association for Computational Linguistics **(ACL Findings), 2025**

- [VideoRAG: Retrieval-Augmented Generation over Video Corpus](https://arxiv.org/abs/2501.05874) \\
Soyeong Jeong\*, Kangsan Kim\*, **Jinheon Baek**\*, and Sung Ju Hwang \\
Findings of the Association for Computational Linguistics **(ACL Findings), 2025**

- [Towards Better Understanding of Program-of-Thought Reasoning in Cross-Lingual and Multilingual Environments](https://arxiv.org/abs/2502.17956) \\
Patomporn Payoungkhamdee, Pume Tuchinda, **Jinheon Baek**, Samuel Cahyawijaya, Can Udomcharoenchaikit, Potsawee Manakul, Peerat Limkonchotiwat, Ekapol Chuangsuwanich, and Sarana Nutanong \\
Findings of the Association for Computational Linguistics **(ACL Findings), 2025**

- [ResearchAgent: Iterative Research Idea Generation over Scientific Literature with Large Language Models](https://arxiv.org/abs/2404.07738) \\
**Jinheon Baek**, Sujay Kumar Jauhar, Silviu Cucerzan, and Sung Ju Hwang \\
Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics **(NAACL), 2025** **(Oral Presentation)** \\
**🏆 5th Most Influential NAACL Paper** ([Paper Digest](https://www.paperdigest.org/2026/03/most-influential-naacl-papers-2026-03-version/), 2026.03)

- [The BiGGen Bench: A Principled Benchmark for Fine-grained Evaluation of Language Models with Language Models](https://arxiv.org/abs/2406.05761) \\
Seungone Kim, Juyoung Suk, Ji Yong Cho, Shayne Longpre, Chaeeun Kim, Dongkeun Yoon, Guijin Son, Yejin Cho, Sheikh Shafayat, **Jinheon Baek**, ..., Graham Neubig, Moontae Lee, Kyungjae Lee, and Minjoon Seo \\
Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics **(NAACL), 2025** **(🏆 Best Paper)**

- [CVQA: Culturally-diverse Multilingual Visual Question Answering Benchmark](https://arxiv.org/abs/2406.05967) \\
David Romero, Chenyang Lyu, Haryo Akbarianto Wibowo, Teresa Lynn, Injy Hamed, Aditya Nanda Kishore, ..., **Jinheon Baek**, ..., Soyeong Jeong, ..., Thamar Solorio, and Alham Fikri Aji \\
Conference on Neural Information Processing Systems **(NeurIPS), 2024** **(Oral Presentation)**

- [Retrieval-Augmented Data Augmentation for Low-Resource Domain Tasks](https://arxiv.org/abs/2402.13482) \\
Minju Seo\*, **Jinheon Baek**\*, James Thorne, and Sung Ju Hwang \\
Adaptive Foundation Models Workshop at NeurIPS **(AFM @ NeurIPS), 2024**

- [An Empirical Study of Multilingual Reasoning Distillation for Question Answering](https://aclanthology.org/2024.emnlp-main.442/) \\
Patomporn Payoungkhamdee, Peerat Limkonchotiwat, **Jinheon Baek**, Potsawee Manakul, Can Udomcharoenchaikit, Ekapol Chuangsuwanich, and Sarana Nutanong \\
Conference on Empirical Methods in Natural Language Processing **(EMNLP), 2024**

- [Rethinking Code Refinement: Learning to Judge Code Efficiency](https://arxiv.org/abs/2410.22375) \\
Minju Seo, **Jinheon Baek**, and Sung Ju Hwang \\
Findings of Empirical Methods in Natural Language Processing **(EMNLP Findings), 2024**

- [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://arxiv.org/abs/2403.14403) \\
Soyeong Jeong, **Jinheon Baek**, Sukmin Cho, Sung Ju Hwang, and Jong C. Park \\
Conference of the North American Chapter of the Association for Computational Linguistics **(NAACL), 2024** \\
**🏆 3rd Most Influential NAACL Paper** ([Paper Digest](https://www.paperdigest.org/2026/03/most-influential-naacl-papers-2026-03-version/), 2026.03)

- [Knowledge-Augmented Large Language Models for Personalized Contextual Query Suggestion](https://arxiv.org/abs/2311.06318) \\
**Jinheon Baek**, Nirupama Chandrasekaran, Silviu Cucerzan, Allen herring, and Sujay Kumar Jauhar \\
The Web Conference **(WWW), 2024**

- [Knowledge-Augmented Language Model Verification](https://arxiv.org/abs/2310.12836) \\
**Jinheon Baek**, Soyeong Jeong, Minki Kang, Jong C. Park, and Sung Ju Hwang \\
Conference on Empirical Methods in Natural Language Processing **(EMNLP), 2023**

- [Test-Time Self-Adaptive Small Language Models for Question Answering](https://arxiv.org/abs/2310.13307) \\
Soyeong Jeong, **Jinheon Baek**, Sukmin Cho, Sung Ju Hwang, and Jong C. Park \\
Findings of Empirical Methods in Natural Language Processing **(EMNLP Findings), 2023**

- [Knowledge-Augmented Reasoning Distillation for Small Language Models in Knowledge-Intensive Tasks](https://arxiv.org/abs/2305.18395) \\
Minki Kang, Seanie Lee, **Jinheon Baek**, Kenji Kawaguchi, and Sung Ju Hwang \\
Conference on Neural Information Processing Systems **(NeurIPS), 2023**

- [Direct Fact Retrieval from Knowledge Graphs without Entity Linking](https://arxiv.org/abs/2305.12416) \\
**Jinheon Baek**, Alham Fikri Aji, Jens Lehmann, and Sung Ju Hwang \\
Annual Meeting of the Association for Computational Linguistics **(ACL), 2023**

- [Phrase Retrieval for Open-Domain Conversational Question Answering with Conversational Dependency Modeling via Contrastive Learning](https://arxiv.org/abs/2306.04293) \\
Soyeong Jeong, **Jinheon Baek**, Sung Ju Hwang, and Jong C. Park \\
Findings of the Association for Computational Linguistics **(ACL Findings), 2023**

- [Knowledge-Augmented Language Model Prompting for Zero-Shot Knowledge Graph Question Answering](https://arxiv.org/abs/2306.04136) \\
**Jinheon Baek**, Alham Fikri Aji, and Amir Saffari \\
Natural Language Reasoning and Structured Explanations Workshop at ACL **(NLRSE @ ACL), 2023** **(🏆 Best Paper)** \\
Matching from Unstructured and Structured Data Workshop at ACL **(MATCHING @ ACL), 2023** **(Oral Presentation)**

- [Personalized Subgraph Federated Learning](https://arxiv.org/abs/2206.10206) \\
**Jinheon Baek**\*, Wonyong Jeong*, Jiongdao Jin, Jaehong Yoon, and Sung Ju Hwang \\
International Conference on Machine Learning **(ICML), 2023**

- [Realistic Conversational Question Answering with Answer Selection based on Calibrated Confidence and Uncertainty Measurement](https://arxiv.org/abs/2302.05137) \\
Soyeong Jeong, **Jinheon Baek**, Sung Ju Hwang, and Jong C. Park \\
Conference of the European Chapter of the Association for Computational Linguistics **(EACL), 2023**

- [Graph Self-supervised Learning with Accurate Discrepancy Learning](https://arxiv.org/abs/2202.02989) \\
Dongki Kim*, **Jinheon Baek**\*, and Sung Ju Hwang \\
Conference on Neural Information Processing Systems **(NeurIPS), 2022**

- [Object Detection in Aerial Images with Uncertainty-Aware Graph Network](https://arxiv.org/abs/2208.10781) \\
Jongha Kim, **Jinheon Baek**, and Sung Ju Hwang \\
Visual Object-oriented Learning meets Interaction Workshop at ECCV **(VOLI Workshop @ ECCV), 2022** 

- [Knowledge Graph-Augmented Language Models for Knowledge-Grounded Dialogue Generation](https://arxiv.org/abs/2305.18846) \\
Minki Kang\*, Jin Myung Kwak\*, **Jinheon Baek**\*, and Sung Ju Hwang \\
Knowledge Retrieval and Language Models Workshop at ICML **(KRLM Workshop @ ICML), 2022** 

- [KALA: Knowledge-Augmented Language Model Adaptation](https://arxiv.org/abs/2204.10555) \\
Minki Kang\*, **Jinheon Baek**\*, and Sung Ju Hwang \\
Annual Conference of the North American Chapter of the Association for Computational Linguistics **(NAACL), 2022** **(Oral Presentation)**

- [Augmenting Document Representations for Dense Retrieval with Interpolation and Perturbation](https://arxiv.org/abs/2203.07735) \\
Soyeong Jeong, **Jinheon Baek**, Sukmin Cho, Sung Ju Hwang, and Jong C. Park \\
Annual Meeting of the Association for Computational Linguistics **(ACL), 2022** **(Oral Presentation)** 

- [Toward Accurate Learning of Graph Representations](/assets/files/master_thesis.pdf) \\
**Jinheon Baek** \\
**Master’s Thesis**, KAIST, 2022

- [Edge Representation Learning with Hypergraphs](https://arxiv.org/abs/2106.15845) \\
Jaehyeong Jo\*, **Jinheon Baek**\*, Seul Lee\*, Dongki Kim, Minki Kang, and Sung Ju Hwang \\
Conference on Neural Information Processing Systems **(NeurIPS), 2021** 

- [Task-Adaptive Neural Network Retrieval with Meta-Contrastive Learning](https://arxiv.org/abs/2103.01495) \\
Wonyong Jeong\*, Hayeon Lee\*, Gun Park\*, Eunyoung Hyung, **Jinheon Baek**, and Sung Ju Hwang \\
Conference on Neural Information Processing Systems **(NeurIPS), 2021** **(Spotlight Presentation)**

- [Unsupervised Document Expansion for Information Retrieval with Stochastic Text Generation](https://arxiv.org/abs/2105.00666) \\
Soyeong Jeong, **Jinheon Baek**, ChaeHun Park, and Jong C. Park \\
Scholarly Document Processing Workshop at NAACL **(SDP Workshop @ NAACL), 2021** **(Oral Presentation)** 

- [Accurate Learning of Graph Representations with Graph Multiset Pooling](https://arxiv.org/abs/2102.11533) \\
**Jinheon Baek***, MinKi Kang\*, and Sung Ju Hwang \\
International Conference on Learning Representations **(ICLR), 2021** 

- [Exploring The Spatial Reasoning Ability of Neural Models in Human IQ Tests](https://www.sciencedirect.com/science/article/pii/S089360802100068X#!) \\
Hyunjae Kim\*, Yookyung Koh\*, **Jinheon Baek**, and Jaewoo Kang \\
**Neural Networks, 2021** 

- [Learning to Extrapolate Knowledge: Transductive Few-shot Out-of-Graph Link Prediction](https://arxiv.org/abs/2006.06648) \\
**Jinheon Baek**, Dong Bok Lee, and Sung Ju Hwang \\
Conference on Neural Information Processing Systems **(NeurIPS), 2020**

# 🎖 Honors and Awards
- Received the Sejong Science Fellowship for Postdoctoral Research, 2026-2031
- Selected as a Gold Reviewer (Top 25%) for ICML 2026
- Awarded the Presidential Science Scholarship for Graduate Study, 2024-2026
- Selected as a Great Reviewer in ACL ARR 2024-2025 Cycles (Multiple Times)
- Quoted in Nature (2025) for Expert Commentary on AI-Generated Research [(Link)](https://www.nature.com/articles/d41586-025-02616-5)
- Received the Best Paper Award at NAACL 2025
- Received the 3rd Place Poster Presentation Award at Citadel \| Citadel Securities PhD Summit, 2025
- Awarded the Travel Grant from KAIST-Google Partnership Program for WWW 2024
- Received the Best Poster Presentation Award at Samsung AI Forum 2023
- Received the Best Paper Award at NLRSE Workshop in ACL 2023
- Awarded the ICML Travel Grant for ICML 2023
- Awarded the Google Travel Grant for NeurIPS 2022
- Selected as a Top Reviewer (Top 10%) for NeurIPS 2022
- Selected as a Highlighted Reviewer (Top 10%) for ICLR 2022
- Selected as a Best Reviewer (Top 10%) for ICML 2021
- Received the Best Paper Award at CKAIA 2020
- Awarded the Samsung Dream Scholarship, 2016-2020
- Received the First Prize in the Graduation Project Competition at Korea University, 2019
- Received the Academic Excellence Award (highest GPA) at Korea University, 2019
- Received the Second Prize for Excellence in the Microsoft Student Partners Activities, 2018
- Nominated as the Representative of Korean for Excellence in Microsoft Student Partners Activities, 2017

<!-- # 📖 Educations
- *2019.06 - 2022.04 (now)*, Lorem ipsum dolor sit amet, consectetur adipiscing elit. Vivamus ornare aliquet ipsum, ac tempus justo dapibus sit amet. 
- *2015.09 - 2019.06*, Lorem ipsum dolor sit amet, consectetur adipiscing elit. Vivamus ornare aliquet ipsum, ac tempus justo dapibus sit amet. 

# 💬 Invited Talks
- *2021.06*, Lorem ipsum dolor sit amet, consectetur adipiscing elit. Vivamus ornare aliquet ipsum, ac tempus justo dapibus sit amet. 
- *2021.03*, Lorem ipsum dolor sit amet, consectetur adipiscing elit. Vivamus ornare aliquet ipsum, ac tempus justo dapibus sit amet.  \| [\[video\]](https://github.com/)

# 💻 Internships
- *2019.05 - 2020.02*, [Lorem](https://github.com/), China. -->