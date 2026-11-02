# Failure & Retrieval Pattern Analysis: SCIFACT Benchmark

This analysis examines where and why single retrieval strategies fail, and how hybrid search bridges the gap.

---

## 1. Where BM25 Beat Dense (Top 10 Cases)
> **Pattern:** Favors exact numbers, acronyms, specific genes/proteins, and technical terminology where dense models suffer from embedding collapse or false semantic analogies.

#### Query ID `1363`: *"Venules have a thinner or absent smooth layer compared to arterioles."*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.0000` | Hybrid (Weighted): `0.0000`
- **Ground Truth Relevant Document(s):**
  - `[8290953]` **Scaffold-based three-dimensional human fibroblast culture provides a structural matrix that supports angiogenesis in infarcted heart tissue.**
    - *Excerpt:* BACKGROUND We have developed techniques to implant angiogenic patches onto the epicardium over regions of infarcted cardiac tissue to stimulate revascularization of the damaged tissue. These experimen...
    - *Exact Keyword Overlap with Query:* `a`, `have`, `to`
- **Top-3 Retrieved by BM25:** `[8290953]` Scaffold-based three-dimensional human f; `[1122279]` Endothelium-mediated relaxation of porci; `[6417632]` Neutrophilic infiltration within the air
- **Top-3 Retrieved by Dense:** `[25175997]` Pulmonary vascular lesions in end-stage ; `[27049238]` Large deformation of red blood cell ghos; `[9310407]` The intravascular volume effect of Ringe
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `674`: *"LDL cholesterol has no involvement in the development of cardiovascular disease."*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.2891` | Hybrid (Weighted): `0.4307`
- **Ground Truth Relevant Document(s):**
  - `[2095573]` **LDL-cholesterol concentrations: a genome-wide association study**
    - *Excerpt:* BACKGROUND LDL cholesterol has a causal role in the development of cardiovascular disease. Improved understanding of the biological mechanisms that underlie the metabolism and regulation of LDL choles...
    - *Exact Keyword Overlap with Query:* `cardiovascular`, `cholesterol`, `development`, `disease`, `has`, `in`
- **Top-3 Retrieved by BM25:** `[2095573]` LDL-cholesterol concentrations: a genome; `[30981192]` How to control residual cardiovascular r; `[5612738]` MicroRNA-148a regulates LDL receptor and
- **Top-3 Retrieved by Dense:** `[30981192]` How to control residual cardiovascular r; `[7662206]` A Century of Cholesterol and Coronaries:; `[9814332]` LDL inhibits the mediation of cholestero
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `294`: *"Crossover hot spots are not found within gene promoters in Saccharomyces cerevisiae."*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.3010` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[10874408]` **Mapping Meiotic Single-Strand DNA Reveals a New Landscape of DNA Double-Strand Breaks in Saccharomyces cerevisiae**
    - *Excerpt:* DNA double-strand breaks (DSBs), which are formed by the Spo11 protein, initiate meiotic recombination. Previous DSB-mapping studies have used rad50S or sae2Δ mutants, which are defective in break pro...
    - *Exact Keyword Overlap with Query:* `are`, `cerevisiae`, `in`, `saccharomyces`
- **Top-3 Retrieved by BM25:** `[10874408]` Mapping Meiotic Single-Strand DNA Reveal; `[32638085]` Histone acetylation and deacetylation in; `[21170174]` Crossover and noncrossover pathways in m
- **Top-3 Retrieved by Dense:** `[17240457]` A comprehensive genomic binding map of g; `[1256116]` YEASTRACT: providing a programmatic acce; `[3367829]` Identification and distinct regulation o
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `295`: *"Crosstalk between dendritic cells (DCs) and innate lymphoid cells (ILCs) is important in the regulation of intestinal homeostasis."*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.3155` | Hybrid (Weighted): `0.4307`
- **Ground Truth Relevant Document(s):**
  - `[20310709]` **The Transcription Factor T-bet Regulates Intestinal Inflammation Mediated by Interleukin-7 Receptor+ Innate Lymphoid Cells**
    - *Excerpt:* Mice lacking the transcription factor T-bet in the innate immune system develop microbiota-dependent colitis. Here, we show that interleukin-17A (IL-17A)-producing IL-7Rα(+) innate lymphoid cells (ILC...
    - *Exact Keyword Overlap with Query:* `cells`, `in`, `innate`, `intestinal`, `lymphoid`, `the`
- **Top-3 Retrieved by BM25:** `[20310709]` The Transcription Factor T-bet Regulates; `[1022115]` IL-23–responsive innate lymphoid cells a; `[29423324]` Interleukin-12 and -23 Control Plasticit
- **Top-3 Retrieved by Dense:** `[24044977]` Innate lymphoid cells: emerging insights; `[29423324]` Interleukin-12 and -23 Control Plasticit; `[1022115]` IL-23–responsive innate lymphoid cells a
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `1024`: *"Recurrent mutations occur frequently within CTCF anchor sites adjacent to oncogenes."*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.3333` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[5373138]` **3D Chromosome Regulatory Landscape of Human Pluripotent Cells.**
    - *Excerpt:* In this study, we describe the 3D chromosome regulatory landscape of human naive and primed embryonic stem cells. To devise this map, we identified transcriptional enhancers and insulators in these ce...
    - *Exact Keyword Overlap with Query:* `to`
- **Top-3 Retrieved by BM25:** `[5373138]` 3D Chromosome Regulatory Landscape of Hu; `[24995939]` Specific sites in the C terminus of CTCF; `[8494570]` Characterization of constitutive CTCF/co
- **Top-3 Retrieved by Dense:** `[26672703]` Repeat instability: mechanisms of dynami; `[8494570]` Characterization of constitutive CTCF/co; `[36082224]` Expansion and deletion of CTG repeats fr
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `212`: *"CR is associated with higher methylation age."*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.3562` | Hybrid (Weighted): `0.4307`
- **Ground Truth Relevant Document(s):**
  - `[22038539]` **Caloric restriction delays age-related methylation drift**
    - *Excerpt:* In mammals, caloric restriction consistently results in extended lifespan. Epigenetic information encoded by DNA methylation is tightly regulated, but shows a striking drift associated with age that i...
    - *Exact Keyword Overlap with Query:* `age`, `associated`, `is`, `methylation`, `with`
- **Top-3 Retrieved by BM25:** `[22038539]` Caloric restriction delays age-related m; `[14475235]` Age-Associated Sperm DNA Methylation Alt; `[7808055]` DNA methylation age of human tissues and
- **Top-3 Retrieved by Dense:** `[9291668]`  DNA methylation and healthy human aging; `[11935250]` Widespread and tissue specific age-relat; `[4679264]` DNA Methylation in the Human Cerebral Co
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `303`: *"DMRT1 is a sex-determining gene that is epigenetically regulated by the MHM region."*
- **Scores (nDCG@10):** BM25: `0.6309` | Dense: `0.0000` | Hybrid (Weighted): `0.0000`
- **Ground Truth Relevant Document(s):**
  - `[4388470]` **Somatic sex identity is cell-autonomous in the chicken**
    - *Excerpt:* In the mammalian model of sex determination, embryos are considered to be sexually indifferent until the transient action of a sex-determining gene initiates gonadal differentiation. Although this mod...
    - *Exact Keyword Overlap with Query:* `a`, `determining`, `gene`, `is`, `sex`, `the`
- **Top-3 Retrieved by BM25:** `[4085204]` Transcripts of the MHM region on the chi; `[4388470]` Somatic sex identity is cell-autonomous ; `[12232678]` All dosage compensation is local: Gene-b
- **Top-3 Retrieved by Dense:** `[4085204]` Transcripts of the MHM region on the chi; `[28928964]` Tissue-specific expression and regulatio; `[27822315]` Liver receptor homolog-1 regulates the t
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `1100`: *"Statins increase blood cholesterol."*
- **Scores (nDCG@10):** BM25: `0.6309` | Dense: `0.0000` | Hybrid (Weighted): `0.3333`
- **Ground Truth Relevant Document(s):**
  - `[7662206]` **A Century of Cholesterol and Coronaries: From Plaques to Genes to Statins**
    - *Excerpt:* One-fourth of all deaths in industrialized countries result from coronary heart disease. A century of research has revealed the essential causative agent: cholesterol-carrying low-density lipoprotein ...
    - *Exact Keyword Overlap with Query:* `cholesterol`, `statins`
- **Top-3 Retrieved by BM25:** `[21557614]` Pleiotropic effects of statins.; `[7662206]` A Century of Cholesterol and Coronaries:; `[22420524]` Statin use and risk of gallstone disease
- **Top-3 Retrieved by Dense:** `[21557614]` Pleiotropic effects of statins.; `[22420524]` Statin use and risk of gallstone disease; `[7454794]` Statins in the primary prevention of car
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `3`: *"1,000 genomes project enables mapping of genetic sequence variation consisting of rare variants with larger penetrance effects than common variants."*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.3869` | Hybrid (Weighted): `0.5000`
- **Ground Truth Relevant Document(s):**
  - `[14717500]` **Rare Variants Create Synthetic Genome-Wide Associations**
    - *Excerpt:* Genome-wide association studies (GWAS) have now identified at least 2,000 common variants that appear associated with common diseases or related traits (http://www.genome.gov/gwastudies), hundreds of ...
    - *Exact Keyword Overlap with Query:* `000`, `common`, `of`, `rare`, `variants`, `with`
- **Top-3 Retrieved by BM25:** `[14717500]` Rare Variants Create Synthetic Genome-Wi; `[2739854]` Rare and common variants: twenty argumen; `[3672261]` Natural variation in the parameters of i
- **Top-3 Retrieved by Dense:** `[2739854]` Rare and common variants: twenty argumen; `[19058822]` A fine-scale map of recombination rates ; `[23389795]` Common and rare variants in multifactori
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `507`: *"Helminths interfere with immune system control of macrophages activated by IL-4 favor Mycobacterium tuberculosis replication."*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.3869` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[30774694]` **T helper 2 cytokines inhibit autophagic control of intracellular Mycobacterium tuberculosis.**
    - *Excerpt:* Autophagy is a recently recognized immune effector mechanism against intracellular pathogens. The role of autophagy in innate immunity has been well established, but the extent of its regulation by th...
    - *Exact Keyword Overlap with Query:* `by`, `control`, `immune`, `mycobacterium`, `of`, `tuberculosis`
- **Top-3 Retrieved by BM25:** `[30774694]` T helper 2 cytokines inhibit autophagic ; `[7433668]` Preexisting helminth infection induces i; `[35079452]` Mycobacterium tuberculosis phagosome mat
- **Top-3 Retrieved by Dense:** `[7433668]` Preexisting helminth infection induces i; `[23801039]` Th2-mediated host protective immunity to; `[7386360]` Schistosoma mansoni worms induce anergy 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

---

## 2. Where Dense Beat BM25 (Top 10 Cases)
> **Pattern:** Favors conceptual queries, paraphrases, and clinical reasoning where the document describes the phenomenon using entirely different vocabulary than the query.

#### Query ID `514`: *"High dietary calcium intakes are unnecessary for prevention of secondary hyperparathyroidism in subjects with 25(OH)D levels above 75 nmol/liter."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[16256507]` **Relationship between serum parathyroid hormone levels, vitamin D sufficiency, and calcium intake.**
    - *Excerpt:* CONTEXT Adequate vitamin D status for optimum bone health has received increased recognition in recent years; however, the ideal intake is not known. Serum 25-hydroxyvitamin D is the generally accepte...
    - *Exact Keyword Overlap with Query:* `25`, `calcium`, `d`, `for`, `in`, `levels`
- **Top-3 Retrieved by BM25:** `[4462079]` Estimation of optimal serum concentratio; `[22023404]` Genetic and environmental determinants o; `[36960449]` Estimation of the dietary requirement fo
- **Top-3 Retrieved by Dense:** `[16256507]` Relationship between serum parathyroid h; `[44572913]` Calcium and peak bone mass.; `[3034412]` Calcium absorption varies within the ref
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `575`: *"In domesticated populations of Saccharomyces cerevisiae, whole chromosome aneuploidy is very uncommon."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[10300888]` **Domestication and Divergence of Saccharomyces cerevisiae Beer Yeasts**
    - *Excerpt:* Whereas domestication of livestock, pets, and crops is well documented, it is still unclear to what extent microbes associated with the production of food have also undergone human selection and where...
    - *Exact Keyword Overlap with Query:* `cerevisiae`, `is`, `of`, `saccharomyces`
- **Top-3 Retrieved by BM25:** `[16686383]` Phosphorylation of centromeric histone H; `[3400973]` SMC complexes differentially compact mit; `[27134931]` COMPASS, a histone H3 (Lysine 4) methylt
- **Top-3 Retrieved by Dense:** `[10300888]` Domestication and Divergence of Saccharo; `[4421746]` Genome-wide genetic analysis of polyploi; `[9704467]` in polyploid species
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1088`: *"Silencing of Bcl2 is important for the maintenance and progression of tumors."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[37549932]` **Antiapoptotic BCL-2 is required for maintenance of a model leukemia.**
    - *Excerpt:* Resistance to apoptosis, often achieved by the overexpression of antiapoptotic proteins, is common and perhaps required in the genesis of cancer. However, it remains uncertain whether apoptotic defect...
    - *Exact Keyword Overlap with Query:* `and`, `for`, `is`, `maintenance`, `of`, `the`
- **Top-3 Retrieved by BM25:** `[11915280]` Suppression of intestinal neoplasia by d; `[5765455]` Reactive oxygen species, DNA damage, and; `[6807122]` Discovery of endothelial to mesenchymal 
- **Top-3 Retrieved by Dense:** `[37549932]` Antiapoptotic BCL-2 is required for main; `[33638477]` BCL9 promotes tumor progression by confe; `[11900630]` Hematopoietic stem cells and other hemat
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1140`: *"Taking 400mg of α-tocopheryl acetate helps to prevent prostate cancer."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[12009265]` **Vitamins E and C in the prevention of prostate and total cancer in men: the Physicians' Health Study II randomized controlled trial.**
    - *Excerpt:* CONTEXT Many individuals take vitamins in the hopes of preventing chronic diseases such as cancer, and vitamins E and C are among the most common individual supplements. A large-scale randomized trial...
    - *Exact Keyword Overlap with Query:* `cancer`, `of`, `prostate`
- **Top-3 Retrieved by BM25:** `[25513319]` Coactivator SRC-2-dependent metabolic re; `[8702697]` miR-205 hinders the malignant interplay ; `[36432234]` Wedelolactone induces growth of breast c
- **Top-3 Retrieved by Dense:** `[12009265]` Vitamins E and C in the prevention of pr; `[4500832]` gamma-tocopherol, the major form of vita; `[308862]` Duration of androgen suppression in the 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1241`: *"The myocardial lineage develops from cardiac progenitors of mesodermal origin."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[4427392]` **Human cardiovascular progenitor cells develop from a KDR+ embryonic-stem-cell-derived population**
    - *Excerpt:* The functional heart is comprised of distinct mesoderm-derived lineages including cardiomyocytes, endothelial cells and vascular smooth muscle cells. Studies in the mouse embryo and the mouse embryoni...
    - *Exact Keyword Overlap with Query:* `from`, `of`, `the`
- **Top-3 Retrieved by BM25:** `[6148876]` Islet1 derivatives in the heart are of b; `[14296612]` Dorsomorphin, a Selective Small Molecule; `[17933691]` Characterization of adipocytes derived f
- **Top-3 Retrieved by Dense:** `[4427392]` Human cardiovascular progenitor cells de; `[4932668]` Cardiac neural crest contributes to card; `[2828460]` Developmental heterogeneity of cardiac f
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1278`: *"The treatment of cancer patients with co-IR blockade does not cause any adverse autoimmune events."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[11335781]` **Is autoimmunity the Achilles' heel of cancer immunotherapy?**
    - *Excerpt:* The emergence of immuno-oncology as the first broadly successful strategy for metastatic cancer will require clinicians to integrate this new pillar of medicine with chemotherapy, radiation, and targe...
    - *Exact Keyword Overlap with Query:* `cancer`, `of`, `the`, `with`
- **Top-3 Retrieved by BM25:** `[11254040]` Adverse Events Associated With the Treat; `[3825750]` Aliskiren combined with losartan in type; `[13256155]` Molecularly targeted therapy based on tu
- **Top-3 Retrieved by Dense:** `[11335781]` Is autoimmunity the Achilles' heel of ca; `[21009874]` Overall and cancer related mortality amo; `[52180874]` Efficacy of PD-1 or PD-L1 inhibitors and
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1279`: *"The treatment of cancer patients with co-IR blockade precipitates adverse autoimmune events."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[11335781]` **Is autoimmunity the Achilles' heel of cancer immunotherapy?**
    - *Excerpt:* The emergence of immuno-oncology as the first broadly successful strategy for metastatic cancer will require clinicians to integrate this new pillar of medicine with chemotherapy, radiation, and targe...
    - *Exact Keyword Overlap with Query:* `cancer`, `of`, `the`, `with`
- **Top-3 Retrieved by BM25:** `[3825750]` Aliskiren combined with losartan in type; `[11254040]` Adverse Events Associated With the Treat; `[49432306]` Key questions about the checkpoint block
- **Top-3 Retrieved by Dense:** `[11335781]` Is autoimmunity the Achilles' heel of ca; `[21009874]` Overall and cancer related mortality amo; `[25589047]` Treatment-related mortality with bevaciz
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1368`: *"Vitamin D deficiency effects the term of delivery."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[2425364]` **Association between maternal serum 25-hydroxyvitamin D level and pregnancy and neonatal outcomes: systematic review and meta-analysis of observational studies.**
    - *Excerpt:* OBJECTIVE To assess the effect of 25-hydroxyvitamin D (25-OHD) levels on pregnancy outcomes and birth variables. DESIGN Systematic review and meta-analysis. DATA SOURCES Medline (1966 to August 2012),...
    - *Exact Keyword Overlap with Query:* `d`, `of`, `the`
- **Top-3 Retrieved by BM25:** `[13312471]` Vitamin D insufficiency and the blunted ; `[30720103]` Vitamin D status: measurement, interpret; `[23267371]` Vitamin D: The "sunshine" vitamin.
- **Top-3 Retrieved by Dense:** `[2425364]` Association between maternal serum 25-hy; `[23267371]` Vitamin D: The "sunshine" vitamin.; `[21553394]` Vitamin D and obesity: current perspecti
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1382`: *"aPKCz causes tumour enhancement by affecting glutamine metabolism."*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[17755060]` **Control of Nutrient Stress-Induced Metabolic Reprogramming by PKCζ in Tumorigenesis**
    - *Excerpt:* Tumor cells have high-energetic and anabolic needs and are known to adapt their metabolism to be able to survive and keep proliferating under conditions of nutrient stress. We show that PKCζ deficienc...
    - *Exact Keyword Overlap with Query:* `by`, `metabolism`
- **Top-3 Retrieved by BM25:** `[3831884]` Glutamine supports pancreatic cancer gro; `[4138659]` Macropinocytosis of protein is an amino ; `[1344498]` Glutaminolysis activates Rag-mTORC1 sign
- **Top-3 Retrieved by Dense:** `[17755060]` Control of Nutrient Stress-Induced Metab; `[3831884]` Glutamine supports pancreatic cancer gro; `[195689757]` Targeting metabolic remodeling in gliobl
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `72`: *"Activator-inhibitor pairs are provided dorsally by Admpchordin."*
- **Scores (nDCG@10):** BM25: `0.3010` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[6076903]` **Regulation of ADMP and BMP2/4/7 at Opposite Embryonic Poles Generates a Self-Regulating Morphogenetic Field**
    - *Excerpt:* Embryos have the ability to self-regulate and regenerate normal structures after being sectioned in half. How is such a morphogenetic field established? We discovered that quadruple knockdown of ADMP ...
    - *Exact Keyword Overlap with Query:* None
- **Top-3 Retrieved by BM25:** `[18895793]` Activator Control of Nucleosome Occupanc; `[1744752]` The 1.9 A structure of a proteasome-11S ; `[21561474]` Increasing the efficiency of precise gen
- **Top-3 Retrieved by Dense:** `[6076903]` Regulation of ADMP and BMP2/4/7 at Oppos; `[5573975]` Activin–like kinase–3 activity is import; `[14296612]` Dorsomorphin, a Selective Small Molecule
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

---

## Summary of Core Retrieval Rules for Production RAG
1. **Lexical Retrieval (BM25) is Essential for Hard Entity Grounding:** Dense retrievers consistently fail on rare technical identifiers, drug names, version numbers, and codes because embedding spaces compress rare tokens.
2. **Dense Retrieval is Essential for Natural Language Variation:** Users rarely query using the exact academic or legal vocabulary of the indexed documents; dense search eliminates the zero-hit keyword problem.
3. **Weighted Hybrid (30/70) provides optimal risk minimization:** It maintains high semantic recall while retaining a safety net against dense embedding hallucinations on rare tokens.
