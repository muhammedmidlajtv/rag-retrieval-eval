# Failure & Retrieval Pattern Analysis: FIQA Benchmark

This analysis examines where and why single retrieval strategies fail, and how hybrid search bridges the gap.

---

## 1. Where BM25 Beat Dense (Top 10 Cases)
> **Pattern:** Favors exact numbers, acronyms, specific genes/proteins, and technical terminology where dense models suffer from embedding collapse or false semantic analogies.

#### Query ID `691`: *"How to categorize credit card payments?"*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.0000` | Hybrid (Weighted): `0.3869`
- **Ground Truth Relevant Document(s):**
  - `[395912]` ****
    - *Excerpt:* "Using the Transfer category is the best place to put these categories, as that accurately reflects what the transaction is. If you have your credit card and bank account linked in Mint, the debit and...
    - *Exact Keyword Overlap with Query:* `card`, `credit`, `to`
- **Top-3 Retrieved by BM25:** `[395912]` ; `[188072]` ; `[89403]` 
- **Top-3 Retrieved by Dense:** `[260087]` ; `[341473]` ; `[183774]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `5125`: *"Regarding Australian CBS takeover of TEN"*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.0000` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[318728]` ****
    - *Excerpt:* "they are purchasing the company"" is this correct? Yes this is correct. If I purchase a ""company"" here in Australia, I also purchase its assets and liabilities Yes that is correct. How can it be NI...
    - *Exact Keyword Overlap with Query:* None
- **Top-3 Retrieved by BM25:** `[318728]` ; `[220137]` ; `[188346]` 
- **Top-3 Retrieved by Dense:** `[336017]` ; `[553333]` ; `[501979]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `6849`: *"What do the points in a stock market index epresent?"*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.0000` | Hybrid (Weighted): `0.2891`
- **Ground Truth Relevant Document(s):**
  - `[44601]` ****
    - *Excerpt:* The All Ords Index consists of the 500 largest companies by market capitalisation listed on the Australia Stock Exchange.  Each stock in the All Ords. Index is given a weighting based on its market ca...
    - *Exact Keyword Overlap with Query:* `a`, `in`, `index`, `market`, `stock`, `the`
- **Top-3 Retrieved by BM25:** `[44601]` ; `[25817]` ; `[59714]` 
- **Top-3 Retrieved by Dense:** `[89192]` ; `[49983]` ; `[370754]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `9385`: *"Meaning of reinvestment"*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.3562` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[403755]` ****
    - *Excerpt:* "1) When it says ""an investment or mutual fund"", is a mutual fund not   an investment? If no, what is the definition of an investment? A mutual fund is indeed an investment. The article probably men...
    - *Exact Keyword Overlap with Query:* `of`
- **Top-3 Retrieved by BM25:** `[403755]` ; `[61787]` ; `[384607]` 
- **Top-3 Retrieved by Dense:** `[61787]` ; `[264184]` ; `[549311]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `9961`: *"Employer rollover from 403b to 401k?"*
- **Scores (nDCG@10):** BM25: `0.6309` | Dense: `0.0000` | Hybrid (Weighted): `0.0000`
- **Ground Truth Relevant Document(s):**
  - `[21311]` ****
    - *Excerpt:* "403b plans are used by school districts, colleges and universities, nonprofit hospitals, charitable foundations and the like for their employees while 401k plans are used by most everybody else. I wo...
    - *Exact Keyword Overlap with Query:* `401k`, `403b`
- **Top-3 Retrieved by BM25:** `[550083]` ; `[21311]` ; `[13275]` 
- **Top-3 Retrieved by Dense:** `[104134]` ; `[63532]` ; `[13275]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `4447`: *"Should I always hold short term bonds till maturity?"*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.4307` | Hybrid (Weighted): `0.5000`
- **Ground Truth Relevant Document(s):**
  - `[286226]` ****
    - *Excerpt:* Risk is reduced but isn't zero The default risk is still there, the issuer can go bankrupt, and you can still loose all or some of your money if restructuring happens. If the bond has a callable optio...
    - *Exact Keyword Overlap with Query:* None
- **Top-3 Retrieved by BM25:** `[286226]` ; `[296420]` ; `[419986]` 
- **Top-3 Retrieved by Dense:** `[296420]` ; `[419986]` ; `[535581]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `932`: *"Is freelance income earned by a U.S. citizen while living abroad subject to state income tax?"*
- **Scores (nDCG@10):** BM25: `0.7904` | Dense: `0.2641` | Hybrid (Weighted): `0.3869`
- **Ground Truth Relevant Document(s):**
  - `[48722]` ****
    - *Excerpt:* No state taxes, but Italy also has a favorable treaty with the US Federal Government. Look into to lowering your federal taxes to 5% ;) its a thick read, http://www.irs.gov/businesses/international/ar...
    - *Exact Keyword Overlap with Query:* `a`, `state`, `to`
  - `[387010]` ****
    - *Excerpt:* "New York will want to you to pay taxes on income from ""New York sources"". I'm not sure what this means to a freelance web developer.  If your wife is doing freelance web development under the same ...
    - *Exact Keyword Overlap with Query:* `a`, `freelance`, `income`, `is`, `to`
- **Top-3 Retrieved by BM25:** `[387010]` ; `[457455]` ; `[326717]` 
- **Top-3 Retrieved by Dense:** `[187706]` ; `[383172]` ; `[303287]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `2154`: *"What tax software automatically determines the best filing status, etc?"*
- **Scores (nDCG@10):** BM25: `0.5000` | Dense: `0.0000` | Hybrid (Weighted): `0.0000`
- **Ground Truth Relevant Document(s):**
  - `[476632]` ****
    - *Excerpt:* "Rob - I'm sorry your first visit here has been unpleasant.  What you are asking for is beyond the capability of most software. If you look at Fairmark.com, you find the standard deduction for married...
    - *Exact Keyword Overlap with Query:* `software`, `the`, `what`
- **Top-3 Retrieved by BM25:** `[360773]` ; `[364613]` ; `[476632]` 
- **Top-3 Retrieved by Dense:** `[171856]` ; `[534454]` ; `[141511]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `3357`: *"Why big clients want the contractor to be incorporated before giving them work"*
- **Scores (nDCG@10):** BM25: `1.0000` | Dense: `0.5000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[209974]` ****
    - *Excerpt:* They believe that it reduces the risk that Revenue Canada will deem you to be an employee and make them pay a whole pile of tax, EI, CPP and so on that should have been paid if you had been hired as a...
    - *Exact Keyword Overlap with Query:* `be`, `the`, `them`, `to`
- **Top-3 Retrieved by BM25:** `[209974]` ; `[37725]` ; `[374145]` 
- **Top-3 Retrieved by Dense:** `[367216]` ; `[413879]` ; `[209974]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

#### Query ID `4968`: *"Reasons behind a large price movement of a penny stock without any recent news releases?"*
- **Scores (nDCG@10):** BM25: `0.5000` | Dense: `0.0000` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[387022]` ****
    - *Excerpt:* "Yes, in my humble opinion, it can be ""safe"" to assume that — but not in the sense that your assumption is necessarily or likely correct. Rather, it can be ""safe"" in the respect that assuming the ...
    - *Exact Keyword Overlap with Query:* None
- **Top-3 Retrieved by BM25:** `[437032]` ; `[230456]` ; `[387022]` 
- **Top-3 Retrieved by Dense:** `[118232]` ; `[539552]` ; `[462135]` 
- **Root Cause Pattern:** **Lexical Precision / Rare Entities.** The query contains specific clinical/technical tokens (or exact keywords) that BM25 matched directly. Dense embeddings drifted to semantically broad documents that lacked this specific condition/entity.

---

## 2. Where Dense Beat BM25 (Top 10 Cases)
> **Pattern:** Favors conceptual queries, paraphrases, and clinical reasoning where the document describes the phenomenon using entirely different vocabulary than the query.

#### Query ID `15`: *"Can I send a money order from USPS as a business?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[325273]` ****
    - *Excerpt:* Sure you can.  You can fill in whatever you want in the From section of a money order, so your business name and address would be fine. The price only includes the money order itself.  You can hand de...
    - *Exact Keyword Overlap with Query:* `a`, `business`, `can`, `from`, `money`, `order`
- **Top-3 Retrieved by BM25:** `[420483]` ; `[321826]` ; `[454734]` 
- **Top-3 Retrieved by Dense:** `[325273]` ; `[224000]` ; `[563884]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `56`: *"Can a entrepreneur hire a self-employed business owner?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[572690]` ****
    - *Excerpt:* Yes. I can by all means start my own company and name myself CEO. If Bill Gates wanted to hire me, I'll take the offer and still be CEO of my own company. Now, whether or not my company makes money an...
    - *Exact Keyword Overlap with Query:* `can`, `hire`
- **Top-3 Retrieved by BM25:** `[594911]` ; `[334603]` ; `[588194]` 
- **Top-3 Retrieved by Dense:** `[572690]` ; `[156554]` ; `[181187]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `549`: *"Where to request ACH Direct DEBIT of funds from MY OWN personal bank account?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `0.6309`
- **Ground Truth Relevant Document(s):**
  - `[214024]` ****
    - *Excerpt:* Call Wells Fargo or go to a branch.  Tell them what you're trying to accomplish, not the vehicle you think you should use to get there.  Don't tell them you want to ACH DEBIT from YOUR ACCOUNT of YOUR...
    - *Exact Keyword Overlap with Query:* `account`, `ach`, `debit`, `from`, `of`, `to`
- **Top-3 Retrieved by BM25:** `[449279]` ; `[376898]` ; `[290160]` 
- **Top-3 Retrieved by Dense:** `[214024]` ; `[240328]` ; `[88077]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `603`: *"Will one’s education loan application be rejected if one doesn't have a payslip providing collateral?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[456440]` ****
    - *Excerpt:* A bank can reject a loan if they feel you do not meet the eligibility criteria.  You can talk to few banks and find out....
    - *Exact Keyword Overlap with Query:* `a`, `if`, `loan`
- **Top-3 Retrieved by BM25:** `[310056]` ; `[95869]` ; `[91982]` 
- **Top-3 Retrieved by Dense:** `[456440]` ; `[433245]` ; `[383238]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `929`: *"Freelancer: Should I start a second bank account?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[367754]` ****
    - *Excerpt:* I feel the need to separate my freelance accounts from my personal accounts. Yes, you should. Should I start another savings account or a current account? Do you need the money for daily spending? Do ...
    - *Exact Keyword Overlap with Query:* `a`, `account`, `i`, `should`, `start`
- **Top-3 Retrieved by BM25:** `[576384]` ; `[148250]` ; `[396792]` 
- **Top-3 Retrieved by Dense:** `[367754]` ; `[64556]` ; `[422908]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1074`: *"How common is “pass-through” health insurance?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[443960]` ****
    - *Excerpt:* "Even though this isn't really personal finance related I still feel like there are some misconceptions here that could be addressed. I don't know where you got the phrase ""pass-through"" insurance f...
    - *Exact Keyword Overlap with Query:* `insurance`, `pass`, `through`
- **Top-3 Retrieved by BM25:** `[490223]` ; `[187085]` ; `[145464]` 
- **Top-3 Retrieved by Dense:** `[443960]` ; `[137449]` ; `[588509]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `1281`: *"How FTB and IRS find mistakes in amended tax returns? Are their processes reliable?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[361415]` ****
    - *Excerpt:* "The FTB, as any government agency, is understaffed and underpaid. Even if someone took a glance and it wasn't just an automated letter - consider the situation: you filed as a LLC and then amended to...
    - *Exact Keyword Overlap with Query:* `amended`, `and`, `ftb`
- **Top-3 Retrieved by BM25:** `[105158]` ; `[427024]` ; `[72209]` 
- **Top-3 Retrieved by Dense:** `[361415]` ; `[556248]` ; `[555406]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `2076`: *"Can vet / veterinary bills be considered deductions (tax-deductible) for Income Tax purposes [Canada]?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `0.6934`
- **Ground Truth Relevant Document(s):**
  - `[184646]` ****
    - *Excerpt:* No. Medical bills for yourself or your human companions may be: Canada Revenue Seeing-eye dogs and the like also get special treatment Nice Doggie There are pet medical insurance policies; but as they...
    - *Exact Keyword Overlap with Query:* `be`, `bills`, `canada`, `for`
  - `[278824]` ****
    - *Excerpt:* "In the US service animals are treated like durable medical equipment from a tax POV, and some expenses can be deducted. Likewise, expenses associated with working animals are business or hobby expens...
    - *Exact Keyword Overlap with Query:* `be`, `can`, `tax`
- **Top-3 Retrieved by BM25:** `[328073]` ; `[527776]` ; `[518624]` 
- **Top-3 Retrieved by Dense:** `[278824]` ; `[184646]` ; `[329101]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `2460`: *"What are the consequences of not respecting a notice period when leaving a job?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[584337]` ****
    - *Excerpt:* It's provincial jurisdiction, so it can vary by province.  In Manitoba, it's different when an employee quits vs. being terminated: Quiting: Being terminated: Edit:  At least in Manitoba, according to...
    - *Exact Keyword Overlap with Query:* `when`
  - `[549180]` ****
    - *Excerpt:* It depends on your employer. They may not care to pursue matters if you don't give enough notice. They might be happy to see you go. Or they might be really sad to see you go, but not feel like they n...
    - *Exact Keyword Overlap with Query:* `not`, `notice`
- **Top-3 Retrieved by BM25:** `[351959]` ; `[68857]` ; `[142660]` 
- **Top-3 Retrieved by Dense:** `[549180]` ; `[584337]` ; `[530037]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

#### Query ID `2486`: *"Is working on a W2 basis, with benefits paid to me, a good idea?"*
- **Scores (nDCG@10):** BM25: `0.0000` | Dense: `1.0000` | Hybrid (Weighted): `1.0000`
- **Ground Truth Relevant Document(s):**
  - `[487791]` ****
    - *Excerpt:* It's hard to answer without knowing all of the details (i.e. what was your salary for each of the options), but I think you probably made a good choice. 1099: Would have required you to pay self-emplo...
    - *Exact Keyword Overlap with Query:* `a`, `good`, `to`
- **Top-3 Retrieved by BM25:** `[382908]` ; `[417295]` ; `[190484]` 
- **Top-3 Retrieved by Dense:** `[487791]` ; `[157157]` ; `[36608]` 
- **Root Cause Pattern:** **Vocabulary Mismatch / Paraphrasing.** The ground truth passage uses different phrasing or synonyms for the concept in the query, causing BM25 keyword matching to fail completely. Dense semantic vectors captured the latent meaning.

---

## 3. Where Hybrid Search Rescued Both (Top 1 Synergy Cases)
> **Pattern:** Cases where neither BM25 nor Dense alone put the document in the top rank, but their combined signals boosted the true document to the top.

#### Query ID `6715`: *"What does it mean if “IPOs - normally are sold with an `underwriting discount` (a built in commission)”"*
- **Scores (nDCG@10):** BM25: `0.1934` | Dense: `0.4144` | Hybrid (Weighted): `0.8503`
- **Ground Truth Relevant Document(s):**
  - `[568526]` ****
    - *Excerpt:* "When an IPO happens, the buyers pay some price (let's say $20 per share) and the seller (the company) receives a different price ($18.60).  Who paid the commission? Well, the commission caused a spre...
    - *Exact Keyword Overlap with Query:* `a`, `an`, `commission`
  - `[13732]` ****
    - *Excerpt:* "Also, in the next sentence, what is buyers commission? Is it referring to the share holder? Or potential share holder? And why does the buyer get commission?  The buyer doesn't get a commission.  The...
    - *Exact Keyword Overlap with Query:* `a`, `commission`, `does`, `in`, `it`, `what`
- **Top-3 Retrieved by BM25:** `[533357]` ; `[593760]` ; `[268241]` 
- **Top-3 Retrieved by Dense:** `[476829]` ; `[491644]` ; `[155461]` 
- **Root Cause Pattern:** **Retrieval Synergy.** BM25 and Dense each surfaced complementary subsets of candidates or partial evidence; weighted score fusion elevated the true relevant document into the top-10.

---

## Summary of Core Retrieval Rules for Production RAG
1. **Lexical Retrieval (BM25) is Essential for Hard Entity Grounding:** Dense retrievers consistently fail on rare technical identifiers, drug names, version numbers, and codes because embedding spaces compress rare tokens.
2. **Dense Retrieval is Essential for Natural Language Variation:** Users rarely query using the exact academic or legal vocabulary of the indexed documents; dense search eliminates the zero-hit keyword problem.
3. **Weighted Hybrid (30/70) provides optimal risk minimization:** It maintains high semantic recall while retaining a safety net against dense embedding hallucinations on rare tokens.
