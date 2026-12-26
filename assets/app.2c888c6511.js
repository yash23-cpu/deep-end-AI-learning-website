"use strict";
/* Deep End extras: career atlas, zone lore and the Drift corner. Plain data; app.js renders it. */
window.DEX={
atlas:{
updated:"December 2026",
domains:[
 {id:"core",n:"AI",x:500,y:300},
 {id:"markets",n:"Markets",x:830,y:150},
 {id:"chain",n:"On-chain",x:880,y:530},
 {id:"economy",n:"Economy",x:150,y:530},
 {id:"company",n:"Company",x:160,y:130}
],
paths:[
{id:"quant",hue:["#4F7CFF", "#B04BFF"],place:"New York, Chicago or London",vision:"It's 6:40 on a January morning in Tribeca, and the bonus letter is in your inbox. Overnight, a signal you built from nothing but an idea and a clean dataset made money in three markets while you slept. You walk to the office along the river with a flat white, already sketching the next hypothesis. Nobody tells you what to research. The market tells you whether you were right.",meters:[3, 5, 3, 5],arc:[["Year 1", "Quant researcher on your first desk", "$300k–$500k total", "A place in the West Village, 55-hour weeks, and learning faster than you ever have."], ["Year 5", "Senior researcher with your own signals", "$600k–$1.5M+", "You choose your problems, take August off, and fly business between the New York and London offices."], ["Year 10", "Portfolio manager or founding partner", "A share of the P&L: seven figures in good years", "Your own book and your own team, or your own fund if you want it."]],perks:["Bonus season every January", "Business class between New York and London", "A team of people smarter than you, on purpose", "Problems with a scoreboard that never lies"],n:"Quant researcher",tag:"AI × quantitative finance",dom:["markets"],x:690,y:190,
 pitch:"Find tiny, repeatable edges in noisy markets and bet real money on them. Prediction is the whole job, and the feedback is brutally honest: the P&L.",
 pay:[["New graduate, top proprietary trading firms and hedge funds (posted base, New York)","$235k–$300k base, plus a discretionary bonus"],["Experienced researcher (posted base)","$165k–$325k base; bonuses tied to performance can multiply total pay"],["Senior portfolio managers at multi-strategy platforms","Uncapped: pay is a share of the profit their book makes"]],
 money:"Very high cash pay early, with a long right tail. Bonuses depend on your desk and the year, so income is volatile. Little equity; it is a salary-and-bonus world.",
 week:[["Mon","Read overnight results from your signals and check the risk report."],["Tue","Clean a new alternative dataset and test whether it carries any information at all."],["Wed","Research review: defend your backtest against colleagues looking for look-ahead bias."],["Thu","Implement the surviving idea in the production research stack."],["Fri","Paper trade it, read two papers, and kill an idea that did not hold up out of sample."]],
 life:"New York, Chicago and London, with smaller hubs in Toronto, Amsterdam, Hong Kong and Singapore. Around 50–60 hour weeks, intense but intellectual, secretive (you do not publish) and very meritocratic. Non-competes of months to years are common when you leave.",
 courses:["prob","stat","opt","alg","info","ml","dl","nlp","tf","rl","sys","research"],
 beyond:[["Shreve, Stochastic Calculus for Finance I and II","https://link.springer.com/book/10.1007/978-0-387-22527-2"],["López de Prado, Advances in Financial Machine Learning (2018)","https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086"],["Hull, Options, Futures, and Other Derivatives","https://www.pearson.com/en-us/subject-catalog/p/options-futures-and-other-derivatives/P200000005938"],["Zhou, A Practical Guide to Quantitative Finance Interviews","https://www.amazon.com/dp/1438236662"]],
 build:["A backtester with purged, embargoed cross-validation (López de Prado) and an honest report of how many strategies you tried","Earnings-call transcripts embedded with a language model: does the tone shift predict post-earnings drift out of sample?","A limit-order-book simulator with a reinforcement-learning execution agent, benchmarked against TWAP"],
 src:[["Quantt, US quant salary guide","https://www.quantt.co.uk/resources/us-quant-salary-guide"],["Hedgeweek on PM pay (May 2026)","https://hedgeweek.com/news/hedge-fund-senior-pm-pay-potential-dwarfs-long-only-compensation"]]},
{id:"invest",hue:["#18C58F", "#E7C04A"],place:"Toronto, New York, Boston or London",vision:"You run a portfolio that will still matter in ten years. Overnight, your agents read every filing in your universe; over breakfast you read the five that matter, then take a call with a CEO who wants your fund on their shareholder register. Your edge is judgement at scale, and it compounds the way your returns do. Friday afternoons, you drive north to the lake.",meters:[3, 4, 4, 3],arc:[["Year 1", "Analyst on a systematic or quantamental team", "$110k–$220k", "Sane hours, mentors who manage billions, and a front-row seat to how capital really moves."], ["Year 5", "Portfolio manager", "$250k–$600k", "Your own sleeve of the fund, annual meetings in Omaha, and summers at the cottage."], ["Year 10", "Senior PM, CIO, or your own fund", "$800k+, plus a share of fees at your own firm", "Capital that trusts your judgement, and the freedom to invest the way you believe in."]],perks:["Weekends that are actually weekends", "Access to the leaders of the companies you own", "Judgement that compounds with every year", "A path to your own fund"],n:"AI investment manager",tag:"AI × investment management",dom:["markets"],x:735,y:330,
 pitch:"Run money over months and years, not milliseconds. Use machine learning to read more companies, more carefully, than any human team, and to build portfolios that survive regime changes.",
 pay:[["Junior to mid-level portfolio manager, long-only asset managers (UK data)","About £75k–£300k total"],["Senior portfolio manager, long-only","Up to about £600k ($800k) total"],["Experienced hedge-fund portfolio manager","£150k–£200k base with bonuses of 150–200% of base"]],
 money:"Strong and steadier than trading, with upside through bonuses and, at your own fund, a share of fees and performance (the famous \"2 and 20\"). Toronto's giant pension funds pay well with excellent hours.",
 week:[["Mon","Investment committee: argue for a position with evidence, not narrative."],["Tue","Have your LLM pipeline read every filing and call in your sector; read the five that matter yourself."],["Wed","Factor and risk attribution: what is the portfolio actually betting on?"],["Thu","Meet a company's management, or an expert in their industry."],["Fri","Write the investment memo and update the model."]],
 life:"New York, Boston, London and Toronto, where the Canadian pension giants such as CPP Investments and Ontario Teachers' are based. Roughly 45–55 hours a week, long horizons, and more reading than coding. Your judgement compounds over a career.",
 courses:["stat","prob","opt","ml","pgm","nlp","tf","agents","safety","research"],
 beyond:[["Gu, Kelly and Xiu, Empirical Asset Pricing via Machine Learning (2020)","https://doi.org/10.1093/rfs/hhaa009"],["Kelly, Malamud and Zhou, The Virtue of Complexity in Return Prediction (2024)","https://doi.org/10.1111/jofi.13298"],["Grinold and Kahn, Active Portfolio Management","https://www.mheducation.com/highered/product/active-portfolio-management-quantitative-approach-producing-superior-returns-selecting-superior-returns-controlling-risk-grinold-kahn/M9780070248823.html"],["Damodaran's free valuation courses","https://pages.stern.nyu.edu/~adamodar/"]],
 build:["Replicate Gu, Kelly and Xiu on public data: which machine-learning models beat linear factor models, and why?","An agent that turns 10-K filings into a structured risk table, evaluated against a hand-labelled sample with intervals","A portfolio-construction study comparing mean–variance, risk parity and hierarchical risk parity out of sample"],
 src:[["Hedgeweek on PM pay (May 2026)","https://hedgeweek.com/news/hedge-fund-senior-pm-pay-potential-dwarfs-long-only-compensation"]]},
{id:"crypto",hue:["#FF4FD8", "#3BE7FF"],place:"Anywhere: Lisbon, Dubai, Singapore or a laptop by the sea",vision:"It's 2 a.m. in Lisbon, and the market never closes. Neither does your curiosity. Your agent just flagged a liquidity pool about to be drained, and you warned the protocol before the attacker moved. Part of your pay arrives in tokens; last year's bug bounty paid for the apartment by the sea. You work from wherever the conference is this month.",meters:[5, 5, 2, 4],arc:[["Year 1", "Researcher at a market maker or protocol", "$150k–$250k, plus tokens", "Remote, global and fast, with friends in every time zone."], ["Year 5", "Lead quant or security researcher", "$300k–$600k, often more in a bull market", "You pick the city. Devcon in the autumn, EthCC in the summer."], ["Year 10", "Founder, fund partner or legendary whitehat", "Uncapped, and volatile", "Ownership of what you build, and a name the whole industry knows."]],perks:["Work from anywhere, for real", "Conference season around the world", "Bug bounties up to seven figures", "Owning a piece of what you build"],n:"Crypto and DeFi quant",tag:"AI × crypto and DeFi",dom:["chain","markets"],x:730,y:445,
 pitch:"Markets that never close, where the exchange itself is open-source code and every transaction is public. Model automated market makers, hunt for exploits before attackers do, and build agents that trade on-chain.",
 pay:[["Mid-career DeFi quant researcher or trader (market makers, crypto funds)","About $180k–$325k+ total, scaling with profit share"],["Tier-one crypto and TradFi crypto desks (crowd-sourced bands)","About $270k–$425k total including bonus or tokens"],["Security researchers","$150k–$200k+ base at audit firms; bug bounties have paid up to $10 million"]],
 money:"Volatile: part of the pay often comes in tokens that can multiply or collapse. Bug bounties and independent research can pay extraordinarily, and many people combine a salary with their own on-chain strategies.",
 week:[["Mon","Post-mortem on a weekend exploit: reconstruct the attack transaction by transaction."],["Tue","Model a new automated market maker's curve and find where its prices can be pushed."],["Wed","Ship an anomaly detector over mempool and on-chain data."],["Thu","Governance call; read a protocol's audit report."],["Fri","Fine-tune your strategy's risk limits, because the market is open all weekend."]],
 life:"Remote-first and global, with hubs in New York, London, Singapore, Dubai, Lisbon and Zug. The 24/7 market makes for irregular hours. The culture is young, pseudonymous and fast, and regulatory risk is part of the job.",
 courses:["alg","prob","stat","info","opt","ml","pgm","rl","agents","safety"],
 beyond:[["Nakamoto, Bitcoin: A Peer-to-Peer Electronic Cash System (2008)","https://bitcoin.org/bitcoin.pdf"],["Buterin, Ethereum Whitepaper (2014)","https://ethereum.org/en/whitepaper/"],["Daian et al., Flash Boys 2.0: Frontrunning, Transaction Reordering, and Consensus Instability in Decentralized Exchanges (2019)","https://arxiv.org/abs/1904.05234"],["Angeris and Chitra, Improved Price Oracles: Constant Function Market Makers (2020)","https://arxiv.org/abs/2003.10001"],["Adams et al., Uniswap v3 Core (2021)","https://app.uniswap.org/whitepaper-v3.pdf"]],
 build:["A graph-learning detector for rug pulls trained on labelled historical tokens, evaluated strictly forward in time","A simulator of a constant-product AMM with arbitrageurs, measuring liquidity providers' loss versus rebalancing","A dashboard that measures MEV extracted per block from public data"],
 src:[["Cointelegraph, highest-paying crypto jobs","https://cointelegraph.com/news/highest-paying-jobs-in-crypto-2025"]]},
{id:"econ",hue:["#FFB347", "#FF6F91"],place:"Seattle, New York, Washington, Toronto or a university town",vision:"Your chart is on the front page of the Financial Times: the first credible estimate of what AI did to wages last year. Mornings, you design experiments for a company with a billion customers. Afternoons, you argue with the best economists alive. Evenings, you write the paper that policymakers will quote. Your influence is the kind money can't buy, though the money is good too.",meters:[4, 3, 5, 3],arc:[["Year 1", "Economist at a tech company or central bank, after a PhD", "$150k–$250k", "Real data, real questions, and a 45-hour week."], ["Year 5", "Senior or principal economist", "$300k–$450k", "Visiting posts, conference keynotes, and a seat where decisions are made."], ["Year 10", "Chief economist, professor or policymaker", "$400k+ in industry, and influence everywhere", "Jackson Hole in August, and your name on the paper everyone cites."]],perks:["Sabbaticals and visiting posts", "Ideas that shape policy", "Stability without boredom", "A voice in the biggest economic question of the century"],n:"AI economist",tag:"AI × economics research",dom:["economy"],x:290,y:440,
 pitch:"Use machine learning to answer causal questions about prices, labour and policy, and study the biggest economic question of the century: what AI itself does to work, growth and inequality.",
 pay:[["Tech-company economist, US (Amazon median total)","About $288k; roughly $212k, $298k and $401k on average at levels L4, L5 and L6"],["Central banks and government research","Lower cash pay, with stability, pensions and policy influence"],["Academic economist","Varies widely by field and school; finance and economics faculty are among the best-paid academics"]],
 money:"Comfortable rather than spectacular, unless you move into tech or finance, where economists are paid like senior scientists. Most research roles require an economics PhD.",
 week:[["Mon","Design a pricing experiment with product and engineering."],["Tue","Estimate a causal effect with double machine learning and argue about the identifying assumptions."],["Wed","Read the new working papers on AI and labour markets."],["Thu","Present results to leadership: one number, its interval, and what to do."],["Fri","Write: a paper, a policy note or an internal memo."]],
 life:"Seattle, New York, the Bay Area, Washington, London, Ottawa and Toronto, plus universities anywhere. Around 40–50 hours a week with an academic rhythm. Prestige comes from ideas and publications rather than profit and loss.",
 courses:["prob","stat","opt","pgm","ml","rl","agents","safety","research"],
 beyond:[["Mullainathan and Spiess, Machine Learning: An Applied Econometric Approach (2017)","https://www.aeaweb.org/articles?id=10.1257/jep.31.2.87"],["Athey and Imbens, Machine Learning Methods That Economists Should Know About (2019)","https://arxiv.org/abs/1903.10075"],["Eloundou et al., GPTs are GPTs: An Early Look at the Labor Market Impact Potential of Large Language Models (2023)","https://arxiv.org/abs/2303.10130"],["Brynjolfsson, Li and Raymond, Generative AI at Work (2023)","https://arxiv.org/abs/2304.11771"],["Angrist and Pischke, Mostly Harmless Econometrics","https://press.princeton.edu/books/paperback/9780691120355/mostly-harmless-econometrics"]],
 build:["Estimate the effect of an LLM tool on worker productivity with a difference-in-differences design on public data","Simulate a market of LLM agents and test whether they collude on price, as Calvano et al. found for Q-learning","A nowcast of monthly inflation from public alternative data, evaluated against real-time consensus"],
 src:[["Levels.fyi, Amazon economist pay","https://www.levels.fyi/companies/amazon/salaries/economist"]]},
{id:"founder",hue:["#FF7A45", "#FF3D7F"],place:"Wherever you decide: San Francisco, New York, Toronto or anywhere",vision:"The first wire hits the account and your co-founder screams. Two years ago it was a notebook and a hunch from DE 504. Today forty people walk into a loft you chose, at hours you set, to build the thing you imagined. You are not employed by anyone. Most days are chaos, and you wouldn't trade a single one.",meters:[5, 5, 1, 5],arc:[["Year 1", "Founder with a prototype and three pilot customers", "Little or nothing: savings and a grant", "Ramen, whiteboards and the purest freedom you'll ever feel."], ["Year 5", "CEO of a funded, growing company", "A modest salary, and equity on paper", "A team you hand-picked, customers who need you, and the board meeting you once feared."], ["Year 10", "Founder after an exit, or of something that lasts", "Anything from zero to life-changing", "Time, money and the right to choose your next impossible problem."]],perks:["Total ownership of your time", "A team you hand-picked", "Demo Day, then the first big customer", "An outcome nobody can cap"],n:"AI-native founder",tag:"AI × building a company",dom:["company","markets","chain","economy"],x:330,y:205,
 pitch:"Take a hard problem that your curriculum lets you see clearly, and turn the solution into a company. The highest variance path on the chart: most attempts fail, and the ones that work can change an industry.",
 pay:[["Before funding","Often nothing; savings, a part-time job or a grant"],["After a seed round","Commonly a modest salary, well below big-tech pay"],["Outcome","Equity. Returns follow a power law: most startups return little, and a few return enormously"]],
 money:"Your expected salary is low and your expected equity value is high but extremely skewed. A sensible plan is to build skills and savings that make two or three serious attempts affordable.",
 week:[["Mon","Talk to five customers, asking about their problem, not your idea (The Mom Test)."],["Tue","Ship: a prototype that solves one painful step end to end."],["Wed","Evals: measure whether the AI part is actually reliable on real customer data."],["Thu","Sell, recruit, or raise, whichever is the bottleneck this week."],["Fri","Look at the numbers, and decide what to stop doing."]],
 life:"Anywhere with talent and customers: San Francisco, New York, Toronto, London or remote. Expect 60–80 hours in the early years and an emotional rollercoaster. In return you get full autonomy and the chance to build exactly what you think should exist.",
 courses:["py","ml","dl","nlp","tf","post","sys","agents","safety","research"],
 beyond:[["Graham, How to Get Startup Ideas","https://paulgraham.com/startupideas.html"],["Graham, Do Things That Don't Scale","https://paulgraham.com/ds.html"],["Y Combinator, Startup School (free)","https://www.startupschool.org/"],["Fitzpatrick, The Mom Test","https://www.momtestbook.com/"]],
 build:["Any capstone from DE 504 or DE 506 rebuilt for one real customer, with their data, their success metric and a signed pilot"],
 theses:[
  {n:"The agentic risk desk",p:"Mid-sized funds cannot afford a 24-hour risk team. An agent watches positions, news, filings and on-chain flows overnight and writes a cited morning risk memo, escalating only what matters.",why:"Agents became reliable enough for long, tool-using tasks only recently, and the evaluation methods of DE 504 tell you when they are not.",edge:["agents","post","safety","stat"],test:"Hand-write memos for three small funds for two weeks. Would they pay for them to continue?",risk:"Trust: one missed risk ends the relationship, so calibrated uncertainty is the product."},
  {n:"On-chain fraud radar",p:"Rug pulls and exploits leave fingerprints before the money moves: unusual approvals, fresh deployers, liquidity games. Sell real-time risk scores to wallets and exchanges.",why:"Public chain data is a perfectly labelled history of past attacks, and losses each year run to billions.",edge:["pgm","ml","safety","alg"],test:"Backtest on labelled historical incidents, forward in time only, and report precision at a fixed alert budget.",risk:"An adversarial market: attackers adapt, so you are building a security company, not a classifier."},
  {n:"An analyst for the long tail",p:"Thousands of small public companies have no analyst coverage. An LLM analyst reads every filing and call and produces research for the funds that invest there.",why:"Coverage of small companies keeps shrinking while models now read financial documents well.",edge:["nlp","tf","agents","research"],test:"Does your pipeline's signal predict post-earnings drift out of sample, without look-ahead?",risk:"Alpha decays when shared; you may end up selling software, not research."},
  {n:"Real-time economic nowcasts",p:"Funds and policy shops wait weeks for official statistics. Nowcast inflation, retail sales and employment from alternative data.",why:"Alternative data is abundant, and modern models combine many weak signals well.",edge:["stat","pgm","ml","gen"],test:"Beat the consensus forecast on two years of past CPI prints, using only data available at the time.",risk:"Data licensing costs and a crowded high end of the market."},
  {n:"Evaluation and assurance for AI agents",p:"Banks and insurers want to deploy agents but must show regulators that they are safe. Offer independent testing, red-teaming and monitoring.",why:"Regulation such as the EU AI Act is turning evaluation into a requirement, and few people can do it rigorously.",edge:["agents","safety","interp","stat"],test:"Run free audits for three AI startups and see whether their customers ask for the report.",risk:"Large consultancies and the model labs may enter the market."},
  {n:"A smart-contract auditing copilot",p:"Combine language models with symbolic execution and fuzzing to find vulnerabilities in contracts before deployment.",why:"Bug bounties pay from day one, so revenue can start before fundraising.",edge:["alg","agents","safety","sys"],test:"Score your tool on past public audit contests: what fraction of known bugs does it find, and with how many false alarms?",risk:"False negatives are catastrophic for the client and for your reputation."}
 ],
 src:[["Y Combinator, Startup School","https://www.startupschool.org/"]]},
{id:"mle",hue:["#2FE0C8", "#4C8DFF"],place:"Anywhere, including remote",vision:"By Friday, ten million people are using the model you shipped. You build the systems that make AI actually work: fast, reliable, measured. Your skills travel anywhere, from a startup in Toronto to a lab in London to a beach house with good Wi-Fi. The work is concrete, the hours are sane, and your options never run out.",meters:[4, 4, 5, 3],arc:[["Year 1", "Machine learning engineer", "CAD $120k–$170k in Toronto; more in the US", "Shipping real things every week, with a life outside work."], ["Year 5", "Senior or staff engineer", "$250k–$500k in the US, with equity", "Remote from wherever you like, with the hardest systems problems in the company."], ["Year 10", "Principal engineer, head of ML or CTO", "$500k+, or founder equity", "Your architecture runs the product, and every door is open."]],perks:["Remote-friendly almost everywhere", "Ship something real every week", "The most portable skills on the chart", "A clear road to CTO"],n:"Machine learning engineer",tag:"Core AI",dom:["core"],x:470,y:395,
 pitch:"Make models work in the real world: data pipelines, training at scale, serving, evaluation and the long tail of failures. The most common AI job, and the foundation for every other path.",
 pay:[["Toronto, all levels (salary guide)","About CAD $120k–$200k, median about $170k base"],["US big tech and AI startups","Usually considerably higher, with equity"]],
 money:"Reliable, high, and portable across industries, including finance and crypto, which hire ML engineers at a premium.",
 week:[["Mon","Debug a silent training regression."],["Tue","Design an evaluation set with the product team."],["Wed","Speed up inference by a factor of two."],["Thu","Code review and a design document."],["Fri","Ship, and write the post-mortem for what broke."]],
 life:"Everywhere, including remote. Typically 40–50 hours a week with good work–life balance outside crunch periods. The most portable skill set on this chart.",
 courses:["py","la","calc","prob","ml","dl","cv","nlp","tf","sys","agents"],
 beyond:[["Huyen, Designing Machine Learning Systems","https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/"],["Google, Rules of Machine Learning","https://developers.google.com/machine-learning/guides/rules-of-ml"]],
 build:["An end-to-end service: a model fine-tuned on your own data, served behind an API with monitoring and an evaluation dashboard"],
 src:[["Morgan McKinley, Toronto ML engineer salary guide","https://www.morganmckinley.com/ca/salary-guide/data/machine-learning-engineer/toronto"]]},
{id:"research",hue:["#7B6CFF", "#3BD5FF"],place:"San Francisco, London, New York, Toronto or Montreal",vision:"You're on stage at NeurIPS, presenting the result your team argued about for months. The training run used more compute than whole countries had a decade ago, and the idea behind it was yours. Your equity is worth more than the house you grew up in, and the questions you get to ask are the biggest there are.",meters:[4, 5, 4, 4],arc:[["Year 1", "Research engineer or resident at a frontier lab", "$250k–$400k total", "Compute you could only dream of, and colleagues whose papers you studied."], ["Year 5", "Research scientist leading projects", "$500k–$1.5M, much of it equity", "First-author papers, talks around the world, and a team that follows your ideas."], ["Year 10", "Research lead or lab founder", "Seven figures or more", "Setting the direction of the field itself."]],perks:["Effectively unlimited compute", "Papers with your name first", "Talks around the world", "Working at the edge of what anyone knows"],n:"Research scientist",tag:"Core AI",dom:["core"],x:590,y:250,
 pitch:"Push the frontier itself: new architectures, training methods, reasoning and science. The path DE 507 and DE 508 prepare you for.",
 pay:[["Frontier labs, entry-level technical staff (self-reported)","Roughly $250k–$370k total"],["Frontier labs, research scientists (self-reported medians)","Around $1M+ at OpenAI; Google DeepMind about $413k at L5 and $590k at L6"],["Academia","Far lower, with freedom and students"]],
 money:"At the top labs, among the best-paid jobs in the world, much of it in equity. A handful of star researchers command packages in the tens of millions.",
 week:[["Mon","Read the weekend's papers; most are noise, one matters."],["Tue","Run the ablation that decides whether the idea is real."],["Wed","Reading group; argue about a result."],["Thu","Debug a training instability at scale."],["Fri","Write up results for the team, with error bars."]],
 life:"San Francisco, London, New York, Toronto (Vector Institute, Cohere and the lab offices) and Montreal. Intense, collaborative and fast-moving, with huge compute budgets. A PhD or an exceptional public research record is usually expected.",
 courses:["la","calc","prob","opt","info","ml","dl","tf","gen","rl","post","theory","interp","research"],
 beyond:[["Schulman, An Opinionated Guide to ML Research","http://joschu.net/blog/opinionated-guide-ml-research.html"]],
 build:["Your DE 508 capstone, posted on arXiv or submitted to a workshop"],
 src:[["HeroHunt, what OpenAI and Anthropic pay (2026)","https://www.herohunt.ai/blog/what-openai-and-anthropic-pay-engineers-2026/"]]},
{id:"safety",hue:["#B8F25B", "#2FD6B0"],place:"San Francisco, London, Berkeley, Toronto or remote",vision:"The model that ships next month is safe because you found what nobody else could see. You traced a dangerous behaviour to a circuit, wrote the evaluation that caught it, and briefed a government about it the following week. You're paid well, respected deeply, and working on what may be the most important problem of the century.",meters:[4, 4, 4, 4],arc:[["Year 1", "Fellow or research engineer on a safety team", "$100k–$350k, depending on lab or nonprofit", "A mission you'd do for free, with people who feel the same."], ["Year 5", "Safety researcher leading a team", "$300k–$800k at frontier labs", "Your evaluations gate the most powerful models in the world."], ["Year 10", "Head of safety, institute director or policy leader", "Influence over how AI is built", "The work your grandchildren might thank you for."]],perks:["A mission worth your whole career", "Briefings with governments", "A small, brilliant community", "Fellowships that fund the switch"],n:"AI safety researcher",tag:"Core AI",dom:["core"],x:400,y:285,
 pitch:"Make sure increasingly capable systems do what we intend: interpretability, evaluations, control and alignment. Arguably the most consequential problem on the chart.",
 pay:[["Frontier labs","Similar to other research roles"],["Government institutes and nonprofits","Usually well below lab pay"]],
 money:"Wide range: lab roles pay like research, while mission-driven organisations pay less. Grants and fellowships help people switch in.",
 week:[["Mon","Design an evaluation for a dangerous capability."],["Tue","Interpretability: trace a behaviour to a circuit."],["Wed","Red-team a new model."],["Thu","Write a safety case."],["Fri","Mentor a fellow; read across the field."]],
 life:"San Francisco, London (the UK AI Security Institute), Berkeley, Toronto and Montreal, plus remote. Mission-driven, collaborative and fast-growing.",
 courses:["dl","tf","rl","post","agents","interp","safety","theory","research"],
 beyond:[["BlueDot Impact, AI safety courses","https://bluedot.org/"]],
 build:["Reproduce a published interpretability or evaluation result, then extend it to a new model"],
 src:[]}
]},
lore:[
{t:"The lost planet",y:"1801",s:md`On the first night of the nineteenth century, the astronomer Giuseppe Piazzi saw a faint point of light in Taurus that moved. He followed it for 41 days, through barely three degrees of sky, and then it slipped into the glare of the Sun. The new object, which he named Ceres, was lost. Astronomers had a handful of noisy measurements covering a tiny arc of an orbit that takes more than four and a half years, and no way to say where it would reappear.

A 24-year-old mathematician in Brunswick, Carl Friedrich Gauss, took the problem on. He reduced the orbit to a few unknowns, linearised the equations, and fitted them to all the observations at once by choosing the parameters that minimised the sum of squared errors, a method he later justified by assuming the errors were normally distributed. His prediction differed sharply from the other astronomers'. On the last night of 1801, Franz von Zach pointed his telescope where Gauss said, and Ceres was there.

That calculation contains most of this zone. It needed calculus to linearise, linear algebra to solve the normal equations, probability to say why least squares is the right criterion, and patient computation by hand. Every model you will train later, from linear regression to a large language model, still starts the same way: a few data points, a loss function and the conviction that the unknown can be found.`},
{t:"A theory of everything said",y:"1948",s:md`In July 1948 a 32-year-old engineer at Bell Labs published "A Mathematical Theory of Communication" in two instalments, in July and October, of the company's technical journal. Claude Shannon had already shown, in his master's thesis, that Boolean logic could design relay circuits. Now he did something bolder: he threw away meaning altogether. A message, he argued, is a choice from a set of possibilities, and what matters is how much uncertainty the choice removes.

From that one move came a quantity he called entropy. The story goes that John von Neumann advised the name, because nobody really knew what entropy was, so Shannon would always win the argument. Shannon proved that every source has a minimum average number of bits per symbol, and every noisy channel a maximum rate at which information can cross it with vanishing error. Neither limit depends on the technology. Engineers spent the next fifty years building codes that approach his bounds.

Shannon also built a mechanical mouse called Theseus that learned its way through a maze, a juggling machine, and a box whose only function was to switch itself off. The theory in this zone has the same flavour: inference, optimisation, algorithms and information are about what can be learned, how fast, and at what cost, independent of any particular machine. Cross-entropy, the loss you will minimise thousands of times in the deeper zones, is Shannon's idea.`},
{t:"A summer at Dartmouth, and two winters",y:"1956",s:md`In 1955 four researchers, John McCarthy, Marvin Minsky, Nathaniel Rochester and Claude Shannon, asked the Rockefeller Foundation to fund a two-month summer study at Dartmouth College. Their proposal began with a conjecture: that "every aspect of learning or any other feature of intelligence can in principle be so precisely described that a machine can be made to simulate it." They expected "a significant advance" from a carefully selected group working together for a summer. McCarthy had coined a name for the field in the proposal: artificial intelligence.

The optimism was extraordinary. In 1958 the US Navy demonstrated Frank Rosenblatt's perceptron, and the New York Times reported that the Navy expected it to be the embryo of a computer that would "walk, talk, see, write, reproduce itself and be conscious of its existence." Then reality arrived. Minsky and Papert's 1969 book showed what single-layer perceptrons could not compute. In 1973 the Lighthill report to the British government concluded that AI had failed to deliver on its promises, and funding collapsed: the first AI winter. A boom in rule-based expert systems in the 1980s ended in a second winter when they proved brittle and expensive to maintain.

Yet the ideas of this zone survived both winters: search, logic, planning, probabilistic reasoning, kernels, ensembles and the statistical theory of learning. They are what modern systems quietly stand on, and the winters themselves are a lesson worth remembering when the next prediction sounds too good.`},
{t:"Two graphics cards in a bedroom",y:"2012",s:md`In 2012 Alex Krizhevsky, a graduate student of Geoffrey Hinton's at the University of Toronto, trained a neural network on two NVIDIA GTX 580 graphics cards, bought for video games, in his bedroom at his parents' house. With Ilya Sutskever he entered it in the ImageNet Large Scale Visual Recognition Challenge, where programs had to name the objects in photographs across a thousand categories. For years the best entries had improved by a point or two at a time.

Their network made the correct label one of its top five guesses on all but 15.3% of the test images. The runner-up's error was 26.2%. The results were presented in October at a workshop in Florence, and the field changed within months. Researchers who had spent careers engineering image features by hand switched to learning them. In December, at the NeurIPS conference at Lake Tahoe, Hinton auctioned the three-person company he had formed with his students, running the bidding by email from a casino hotel room. Google won, for $44 million.

None of the ingredients was new. Convolutional networks dated to the 1980s and backpropagation to 1986. What had changed was data, from the ImageNet project's millions of labelled images, and compute, from graphics processors. This zone is the deep learning that followed: the optimisation tricks that made deep networks train, the transformer, large language models and modern generative modelling.`},
{t:"Move 37",y:"2016",s:md`On 10 March 2016, in a hotel in Seoul, DeepMind's AlphaGo played its 37th move against Lee Sedol, one of the strongest Go players in the world. It placed a stone on the fifth line from the edge, a shoulder hit that centuries of human practice considered a mistake. The commentators assumed it was an error. Lee Sedol left the room and took nearly fifteen minutes to reply. AlphaGo's own policy network had estimated that a human would play the move about once in ten thousand times. It won the game.

AlphaGo combined deep networks trained on human games with reinforcement learning from millions of games against itself and a tree search that looked ahead. It won the match four games to one. Lee's victory came in game four with his own move 78, which commentators called a "divine move". Three years later he retired, saying that AI was "an entity that cannot be defeated."

Move 37 is the emblem of this zone because it showed a learning system discovering something its makers did not know. The frontier is about that possibility and its consequences: reinforcement learning and reasoning models that discover strategies, systems engineered at enormous scale, agents that act, the attempt to understand what networks have learned, the work of keeping them safe, the theory that might explain them, and finally your own research.`}
],
drift:{
history:[
["1801","Gauss finds Ceres","Least squares, put to work to recover a lost planet from 41 days of observations."],
["1843","Note G","Ada Lovelace publishes the first algorithm meant for a machine, for computing Bernoulli numbers on Babbage's Analytical Engine, and warns that the engine \"has no pretensions whatever to originate anything\"."],
["1854","The Laws of Thought","George Boole reduces logic to algebra, a century before anyone builds a circuit with it."],
["1936","On Computable Numbers","Turing defines the universal machine and proves that no program can decide whether every program halts."],
["1943","A logical calculus of neurons","McCulloch and Pitts model neurons as threshold logic units and show that networks of them can compute logical functions."],
["1948","Information theory","Shannon defines entropy and the limits of compression and communication."],
["1950","The imitation game","Turing proposes replacing \"can machines think?\" with a test of conversation, and answers nine objections, including one from extrasensory perception."],
["1951","SNARC","Marvin Minsky and Dean Edmonds build a learning machine of 40 artificial neurons from vacuum tubes and a surplus autopilot part, to simulate a rat in a maze."],
["1956","Dartmouth","The summer workshop that names the field."],
["1958","The perceptron","Rosenblatt's learning machine, and a newspaper prediction that it would one day be conscious."],
["1966","ELIZA","Joseph Weizenbaum's simple pattern-matching therapist. His secretary asked him to leave the room so she could talk to it privately."],
["1969","Perceptrons","Minsky and Papert show the limits of single-layer networks."],
["1973","The Lighthill report","A damning review in Britain helps bring on the first AI winter."],
["1986","Backpropagation","Rumelhart, Hinton and Williams show that hidden layers can learn useful representations."],
["1989","Reading ZIP codes","Yann LeCun's convolutional networks at Bell Labs learn to read handwritten digits; versions later read a large share of the cheques written in the United States."],
["1997","Deep Blue, and the LSTM","IBM's machine beats Kasparov at chess; the same year, Hochreiter and Schmidhuber publish the long short-term memory network."],
["2006","Deep belief nets","Hinton, Osindero and Teh show that deep networks can be trained layer by layer, and \"deep learning\" gets its name."],
["2009","ImageNet","Fei-Fei Li's team labels millions of images using crowdworkers on Mechanical Turk."],
["2012","AlexNet","Two gaming GPUs, 15.3% top-5 error, and a new era."],
["2014","Generative adversarial networks","Ian Goodfellow has the idea during an argument at a Montreal bar and, the story goes, codes it that night."],
["2016","Move 37","AlphaGo plays a move no human would, and wins."],
["2017","Attention Is All You Need","Eight Google researchers publish the transformer."],
["2020","GPT-3 and AlphaFold 2","Few-shot learning from scale; protein structures predicted to near-experimental accuracy."],
["2022","ChatGPT","A chat interface on a language model becomes, by most estimates, the fastest-growing consumer application in history."],
["2024","Nobel Prizes","Hopfield and Hinton receive the physics prize for neural networks; Hassabis and Jumper share the chemistry prize for AlphaFold."]
],
papers:[
["Turing, Computing Machinery and Intelligence (1950)","https://doi.org/10.1093/mind/LIX.236.433","The founding paper of AI is witty, prophetic, and takes telepathy seriously as an objection to machine intelligence."],
["Lehman et al., The Surprising Creativity of Digital Evolution (2018)","https://arxiv.org/abs/1803.03453","Dozens of researchers' stories of evolved programs cheating: creatures that exploit physics bugs, and a sorting program that deleted the list."],
["Szegedy et al., Intriguing Properties of Neural Networks (2013)","https://arxiv.org/abs/1312.6199","The paper that found adversarial examples: imperceptible changes that make a network see an ostrich."],
["Su, Vargas and Sakurai, One Pixel Attack for Fooling Deep Neural Networks (2017)","https://arxiv.org/abs/1710.08864","Sometimes one pixel is enough."],
["Rosenfeld, Zemel and Tsotsos, The Elephant in the Room (2018)","https://arxiv.org/abs/1808.03305","Paste an elephant into a living room and watch an object detector lose its mind."],
["Ulyanov, Vedaldi and Lempitsky, Deep Image Prior (2017)","https://arxiv.org/abs/1711.10925","An untrained network restores images: the architecture alone already knows what natural images look like."],
["Power et al., Grokking (2022)","https://arxiv.org/abs/2201.02177","Networks that memorise, then, long after, suddenly understand."],
["Ha and Schmidhuber, World Models (2018)","https://arxiv.org/abs/1803.10122","An agent that learns to drive inside its own dream."],
["Mordvintsev et al., Growing Neural Cellular Automata (2020)","https://distill.pub/2020/growing-ca/","Tiny local rules that grow a lizard emoji and regrow it when damaged."],
["Thompson, Reflections on Trusting Trust (1984)","https://doi.org/10.1145/358198.358210","A Turing Award lecture showing how a compiler can hide a backdoor that no source code reveals. Required reading for anyone who thinks about AI backdoors."],
["Chollet, On the Measure of Intelligence (2019)","https://arxiv.org/abs/1911.01547","What would it mean to measure intelligence rather than skill? With a benchmark of puzzles that stumped AI for years."],
["Hessel et al., Do Androids Laugh at Electric Sheep? (2022)","https://arxiv.org/abs/2209.06293","Can models understand the New Yorker cartoon caption contest? Mostly not, which is its own kind of insight."]
],
proofs:[
{t:"There are infinitely many primes",by:"Euclid, about 300 BC",s:md`Suppose $p_1, \ldots, p_n$ were all the primes, and let $N = p_1p_2\cdots p_n + 1$. Dividing $N$ by any $p_i$ leaves remainder 1, so no $p_i$ divides $N$. But $N > 1$ has a prime factor, which must be a prime missing from the list. ∎`},
{t:"The square root of 2 is irrational",by:"The Pythagoreans",s:md`Suppose $\sqrt2 = a/b$ in lowest terms. Then $a^2 = 2b^2$, so $a^2$ is even and hence $a$ is even, say $a = 2c$. Then $4c^2 = 2b^2$, so $b^2 = 2c^2$ and $b$ is even too, contradicting lowest terms. ∎`},
{t:"The real numbers cannot be listed",by:"Cantor, 1891",s:md`Suppose $x_1, x_2, \ldots$ listed every real number in $(0, 1)$, written in decimal. Build $y$ whose $n$-th digit is 5 if the $n$-th digit of $x_n$ is not 5, and 4 if it is. Then $y$ differs from every $x_n$ in the $n$-th digit, and, since it uses no 0s or 9s, it has only one decimal expansion. So $y$ is a real number in $(0, 1)$ missing from the list. ∎

Some infinities are bigger than others.`},
{t:"No program decides halting",by:"Turing, 1936",s:md`Suppose a program $H(P, x)$ always correctly answered whether program $P$ halts on input $x$. Build $D(P)$: if $H(P, P)$ says "halts", loop forever; otherwise halt. Now run $D$ on itself. If $D(D)$ halts, then $H(D, D)$ said "halts", so $D(D)$ loops. If $D(D)$ loops, then $H$ said "loops", so $D(D)$ halts. Either way, a contradiction, so $H$ cannot exist. ∎

It is Cantor's diagonal argument again, aimed at programs.`},
{t:"No compressor shrinks every file",by:"A counting argument",s:md`There are $2^n$ files of exactly $n$ bits, but only $2^0 + 2^1 + \cdots + 2^{n-1} = 2^n - 1$ files shorter than $n$ bits. A lossless compressor must map different files to different outputs, so it cannot map all $2^n$ files of length $n$ to shorter ones. ∎

Every compressor that shrinks some files must lengthen others. Compression works only because real data is not random: Shannon's entropy measures exactly how far from random it is.`},
{t:"Relative entropy is never negative",by:"Gibbs' inequality",s:md`For distributions $p$ and $q$ on the same finite set, by Jensen's inequality for the concave logarithm,
$$-\mathrm{KL}(p\Vert q) = \sum_xp(x)\log\frac{q(x)}{p(x)}\le\log\sum_xp(x)\frac{q(x)}{p(x)} = \log\sum_{x: p(x) > 0}q(x)\le\log1 = 0.$$
So $\mathrm{KL}(p\Vert q)\ge0$, with equality only when $p = q$. ∎

This one line is why cross-entropy loss is minimised by predicting the true distribution.`},
{t:"The perceptron always finds a separator",by:"Novikoff, 1962",s:md`Suppose some unit vector $u$ separates the data with margin $\gamma$, so $y_iu^\top x_i\ge\gamma$, and $\lVert x_i\rVert\le R$. The perceptron starts at $w = 0$ and, on each mistake, adds $y_ix_i$. After $k$ mistakes, each update increased $u^\top w$ by at least $\gamma$, so $u^\top w\ge k\gamma$. Each update was a mistake, so $y_iw^\top x_i\le0$ and $\lVert w\rVert^2$ grew by at most $R^2$, giving $\lVert w\rVert^2\le kR^2$. By Cauchy–Schwarz, $k\gamma\le u^\top w\le\lVert w\rVert\le\sqrt kR$, so $k\le(R/\gamma)^2$. ∎

The number of mistakes depends on the margin, not on the dimension, an idea that runs all the way to support vector machines and the margin bounds of DE 507.`}
]}
};

/* Short-term purpose: what each module adds to the course capstone. Shown on the course and module pages. */
window.DEX.why={
py:{goal:"Everything in DE 101 is one part of one machine: a program that reads a whole book and learns to write like it, one character at a time. That machine is your capstone. Each module hands you one of its parts.",cap:"Your n-gram language model",
mods:{
py1:{piece:"Loops, and knowing when to stop",lvl:"base",
now:"Write a loop that improves a guess until it is good enough and stops at exactly the right moment. You will compute square roots to twelve digits without math.sqrt.",
combo:"This loop, plus Module 2's functions that take other functions, gives you a solver that finds where any function you hand it hits zero.",
cap:"Every counting and scoring loop in the model is a plain loop like these. Requirement 6 tests that probabilities sum to 1, and that test cannot use ==, because 0.1 + 0.2 is not 0.3 inside a computer. You will test it with a tolerance, which is this module's stopping rule.",
links:{"Numbers are not mathematics":"Your capstone test that probabilities sum to 1 needs a tolerance (math.isclose), for exactly this reason.","Stopping criteria":"The same idea, a relative tolerance, is how you will check the model's probabilities in Requirement 6."}},
py2:{piece:"Small functions that build bigger ones",lvl:"direct",
now:"Turn any function into its derivative, chain functions together, and make a hopelessly slow recursive function instant by remembering its answers: fib(90) in microseconds.",
combo:"Memoisation is a dictionary of remembered answers. Add Module 3's counting dictionaries and you have the storage idea behind every n-gram model.",
cap:"Requirement 3's stupid backoff is recursion. If a five-character context was never seen, ask the four-character model, then three, down to one, the base case. Add-k smoothing is a function wrapped around your probability function. The whole capstone is five small functions composed: count, prob, score, sample, generate.",
links:{"Recursion and induction":"Backoff from order n to order n − 1 is this recursion, and the one-character model is its base case.","Memoisation and dynamic programming":"A memo table is a dictionary of remembered results. Your n-gram counts are a dictionary of remembered contexts."}},
py3:{piece:"Counting with dictionaries: the model itself",lvl:"core",
now:"Build a working bigram model in Lab 3. Give it a letter and it predicts the next one, and it can score how likely any piece of text is.",
combo:"Modules 1 and 2 plus this one give you a bigram model. Swap the single previous letter for the last n − 1 letters and you have the capstone.",
cap:"Requirements 2 and 4, directly. Lab 3 is the capstone at n = 2: bigram_counts becomes counts keyed by context strings, and perplexity is exp(−avg_log_prob). The cost analysis answers the write-up's question about contexts: their number grows roughly like (alphabet size) to the power n − 1, until the book runs out of text to fill them.",
links:{"Hash tables":"Dictionary lookups take constant time on average, which is why counting every n-gram in a whole book takes seconds rather than hours.","The ML lens: counting is modelling":"This section is the capstone in miniature."}},
py4:{piece:"Packaging the model as one object",lvl:"later",
now:"Make your own types work with +, *, ==, len and for loops, exactly like Python's built-in types.",
combo:"A class with fit, prob and generate methods, plus Module 3's counts, gives you a model object your command-line tool can build and call.",
cap:"The weakest link to the capstone, honestly. You can pass it with plain functions. A class only makes it tidier, and a generator can stream n-grams from a long book without building a giant list. The real payoff comes later: PyTorch's nn.Module, used throughout DE 303 and DE 404, is built on exactly this data model.",
links:{"Iterators and generators":"A generator can yield every n-gram of a book one at a time, so the text never has to sit in memory as one enormous list."}},
py5:{piece:"Sampling new text, reproducibly",lvl:"direct",
now:"Replace slow loops with one-line array operations, write a softmax that never overflows, and make randomness repeatable with a seed.",
combo:"A stable softmax, plus Module 3's counts, turns counts into probabilities that temperature can sharpen or flatten before you sample the next character.",
cap:"Requirements 5 and 6. Generation with temperature is softmax(log counts ÷ T) followed by a draw from a seeded np.random.default_rng. The seed is what makes your 'generation is reproducible' test pass. Arrays also make the perplexity plot for n = 1 to 8 a few lines.",
links:{"A stable softmax":"Temperature sampling in the capstone is this softmax with the scores divided by T.","Randomness, done properly":"Your reproducibility test in Requirement 6 needs a seeded Generator, built exactly as here."}},
py6:{piece:"Log probabilities that never collapse to zero",lvl:"support",
now:"Spot when floating point will betray you, and compute sums, variances and log-sum-exp that stay accurate on hostile data.",
combo:"Log probabilities, plus Module 3's avg_log_prob, give you a perplexity score that works on a whole held-out chapter.",
cap:"Requirement 4, mainly through log probabilities. Multiply the probabilities of a whole chapter's characters and the product underflows to exactly 0.0. Add their logs instead, and perplexity is exp(−mean). Log-sum-exp helps if you interpolate in log space. Kahan sums and Welford's method matter less here; they come back in training loops later.",
links:{"How a double is stored":"The smallest positive double is about 5 × 10⁻³²⁴. A product of just 400 character probabilities of 0.1 is already below it, and a book has hundreds of thousands of characters.","The log-sum-exp trick":"If your capstone interpolates orders in log space, this is how you add the probabilities without leaving logs."}}
}}};

;
"use strict";
(()=>{
/* ================= utilities ================= */
const $=s=>document.querySelector(s);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const app=$("#app");
const DAY=864e5;
const dkey=(t=Date.now())=>{const d=new Date(t);return d.getFullYear()+"-"+String(d.getMonth()+1).padStart(2,"0")+"-"+String(d.getDate()).padStart(2,"0")};
const dayNum=(t=Date.now())=>{const d=new Date(t);return Math.floor((Date.UTC(d.getFullYear(),d.getMonth(),d.getDate()))/DAY)};
const fmtM=m=>Math.round(m).toLocaleString("en-US")+" m";
const pct=x=>Math.round(x*100)+"%";
const plural=(n,w,p)=>n+" "+(n===1?w:(p||w+"s"));
const I={
 check:'<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" style="fill:var(--lum)"/><path d="M5 9.2l2.6 2.6L13 6.4" fill="none" stroke="#032" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
 open:'<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="7.5" fill="none" stroke="currentColor" stroke-opacity=".5" stroke-width="1.5"/></svg>',
 lock:'<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="7" width="10" height="7.5" rx="1.6" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M5.3 7V5a2.7 2.7 0 0 1 5.4 0v2" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>',
 chev:'<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M4.5 2.5L8 6l-3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>',
 map:'<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><path d="M11 2v18M7 5h8M8 9h6M9 13h4M10 17h2" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>',
 rev:'<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><path d="M4 11a7 7 0 1 0 2.2-5.1M4 3.5V7h3.5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>',
 lib:'<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><path d="M4 4h4v14H4zM9.5 4h4v14h-4zM15 5l3.4-.9 3 13.4-3.4.9z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" transform="translate(-1 0)"/></svg>',
 pf:'<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><path d="M3.5 7.5h15v10.5h-15zM8 7.5V5h6v2.5M3.5 12h15" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>',
 log:'<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><path d="M4 18V9M9 18V4M14 18v-6M19 18V7" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
 atlas:'<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><circle cx="11" cy="11" r="8.5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M14.5 7.5l-2 5-5 2 2-5z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>',
 drift:'<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><path d="M3 9c2.7 0 2.7-2 5.3-2s2.7 2 5.4 2 2.6-2 5.3-2M3 15c2.7 0 2.7-2 5.3-2s2.7 2 5.4 2 2.6-2 5.3-2" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>',
 dive:'<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2v10M4 8l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
 set:'<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><circle cx="11" cy="11" r="3" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M11 2.5v3M11 16.5v3M2.5 11h3M16.5 11h3M5 5l2.1 2.1M14.9 14.9L17 17M5 17l2.1-2.1M14.9 7.1L17 5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>'
};

/* ================= markdown + math ================= */
const KX=(t,d)=>{try{return window.katex?katex.renderToString(t,{displayMode:d,throwOnError:false,strict:"ignore",trust:false,output:"html"}):esc(t)}catch(e){return esc(t)}};
const PYKW=new Set("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "));
function hl(code,lang){
  if(!/^(py|python|)$/.test(lang||""))return esc(code);
  const re=/(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|[rbfu]{0,2}"(?:\\.|[^"\\\n])*"|[rbfu]{0,2}'(?:\\.|[^'\\\n])*')|(\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\b)|([A-Za-z_]\w*)/g;
  let out="",i=0,m;
  while((m=re.exec(code))){out+=esc(code.slice(i,m.index));
    if(m[1])out+=`<span style="color:#6f8c99;font-style:italic">${esc(m[1])}</span>`;
    else if(m[2])out+=`<span style="color:#ffcf8a">${esc(m[2])}</span>`;
    else if(m[3])out+=`<span style="color:#b7a6ff">${esc(m[3])}</span>`;
    else if(PYKW.has(m[4]))out+=`<span style="color:var(--lum)">${m[4]}</span>`;
    else out+=esc(m[4]);
    i=re.lastIndex}
  return out+esc(code.slice(i));
}
function inl(s){
  s=esc(s);
  s=s.replace(/\*\*([^*]+?)\*\*/g,"<strong>$1</strong>");
  s=s.replace(/(^|[^*\w])\*([^*\n]+?)\*(?!\w)/g,"$1<em>$2</em>");
  s=s.replace(/\[([^\]]+)\]\((https?:[^)\s]+|#[^)\s]*)\)/g,(m,t,u)=>`<a href="${u}"${u[0]==="#"?"":' target="_blank" rel="noopener"'}>${t}</a>`);
  return s;
}
const MDC=new Map();
function md(src){
  if(!src)return"";const key=String(src),hit=MDC.get(key);if(hit!==undefined)return hit;const out=md0(key);if(MDC.size>600)MDC.clear();MDC.set(key,out);return out}
function md0(src){
  src=String(src).replace(/\\`/g,"`").replace(/\r/g,"");
  const ph=[];const P=h=>{ph.push(h);return"\u0000"+(ph.length-1)+"\u0000"};
  src=src.replace(/```(\w*)\n([\s\S]*?)```/g,(m,l,c)=>"\n"+P(`<pre><code>${hl(c.replace(/\n$/,""),l)}</code></pre>`)+"\n");
  src=src.replace(/`([^`\n]+)`/g,(m,c)=>P(`<code>${esc(c)}</code>`));
  src=src.replace(/\$\$([\s\S]+?)\$\$/g,(m,t)=>P(KX(t.trim(),true)));
  src=src.replace(/(^|[^\\$])\$([^$\n]+?)\$/g,(m,p,t)=>p+P(KX(t,false)));
  src=src.replace(/\\\$/g,"$");
  const L=src.split("\n");let h="",i=0;
  const isBlock=l=>/^\s*$/.test(l)||/^:::/.test(l)||/^\u0002\d+\u0002$/.test(l.trim())||/^#{1,4}\s/.test(l)||/^\s*([-*]|\d+\.)\s/.test(l)||/^>\s?/.test(l)||/^\|/.test(l)||/^\u0000\d+\u0000$/.test(l.trim())&&/<pre|katex-display/.test(ph[+l.trim().slice(1,-1)]||"");
  while(i<L.length){
    let l=L[i];
    if(/^\s*$/.test(l)){i++;continue}
    let m;
    if((m=l.match(/^(#{1,4})\s+(.*)/))){const n=Math.min(4,m[1].length+1);h+=`<h${n}>${inl(m[2])}</h${n}>`;i++;continue}
    if(/^\u0000\d+\u0000$/.test(l.trim())&&/^<pre|katex-display/.test(ph[+l.trim().slice(1,-1)]||"")){h+=l.trim();i++;continue}
    if(/^\u0002\d+\u0002$/.test(l.trim())){h+=l.trim();i++;continue}
    if((m=l.match(/^:::(check|pitfall|example)\s*(.*)$/))){const kind=m[1],title=m[2];let b=[];i++;while(i<L.length&&!/^:::\s*$/.test(L[i])){b.push(L[i]);i++}i++;
      h+=kind==="check"?`<details class="chk"><summary><span class="k">Check yourself</span><span class="q">${inl(title)}</span></summary><div class="a">${md2(b.join("\n"))}</div></details>`
        :`<aside class="call ${kind}"><p class="k">${kind==="pitfall"?"Pitfall":"Worked example"}${title?": "+inl(title):""}</p>${md2(b.join("\n"))}</aside>`;continue}
    if(/^>\s?/.test(l)){let b=[];while(i<L.length&&/^>\s?/.test(L[i])){b.push(L[i].replace(/^>\s?/,""));i++}h+=`<blockquote>${md2(b.join("\n"))}</blockquote>`;continue}
    if(/^\|/.test(l)){let rows=[];while(i<L.length&&/^\|/.test(L[i])){rows.push(L[i]);i++}
      const cells=r=>r.replace(/^\||\|$/g,"").split("|").map(c=>c.trim());
      let t="<table>";rows.forEach((r,k)=>{if(/^\|?\s*:?-{2,}/.test(r))return;const tag=k===0?"th":"td";t+="<tr>"+cells(r).map(c=>`<${tag}>${inl(c)}</${tag}>`).join("")+"</tr>"});h+=t+"</table>";continue}
    if((m=l.match(/^\s*([-*]|\d+\.)\s+/))){const ord=/\d/.test(m[1]);let items=[],cur=null;
      while(i<L.length){const x=L[i];const mm=x.match(/^\s*([-*]|\d+\.)\s+(.*)/);
        if(mm&&(/\d/.test(mm[1])===ord)){if(cur!==null)items.push(cur);cur=mm[2];i++}
        else if(/^\s{2,}\S/.test(x)&&cur!==null){cur+=" "+x.trim();i++}
        else break}
      if(cur!==null)items.push(cur);
      h+=(ord?"<ol>":"<ul>")+items.map(x=>`<li>${inl(x)}</li>`).join("")+(ord?"</ol>":"</ul>");continue}
    let p=[];while(i<L.length&&!isBlock(L[i])){p.push(L[i]);i++}
    if(!p.length){p.push(L[i]);i++}
    h+=`<p>${inl(p.join(" "))}</p>`;
  }
  return h.replace(/\u0000(\d+)\u0000/g,(m,k)=>ph[+k]).replace(/\u0000(\d+)\u0000/g,(m,k)=>ph[+k]);
  function md2(s){return md(s.replace(/\u0000(\d+)\u0000/g,(m,k)=>/^<pre|katex-display/.test(ph[+k])?"\u0002"+k+"\u0002":"\u0001"+k+"\u0001")).replace(/[\u0001\u0002](\d+)[\u0001\u0002]/g,(m,k)=>ph[+k])}
}

/* ================= curriculum index ================= */
const ZONES=[
 {n:"Sunlit zone",a:0,b:200,c:"var(--z1)",d:"The mathematical and programming bedrock. Every deeper idea in this curriculum is written in the language of these four courses: code, vectors, derivatives and probability."},
 {n:"Twilight zone",a:200,b:1000,c:"var(--z2)",d:"Inference, optimization, algorithms and information. The theory that turns data into decisions, and the vocabulary every research paper assumes you already have."},
 {n:"Midnight zone",a:1000,b:4000,c:"var(--z3)",d:"Classical artificial intelligence and machine learning: search, logic, planning, graphical models, kernels and ensembles. Seventy years of ideas that modern systems still stand on."},
 {n:"Abyssal zone",a:4000,b:6000,c:"var(--z4)",d:"Deep learning in full: optimization of deep networks, vision, language, the transformer, large language models and modern generative modelling."},
 {n:"Hadal zone",a:6000,b:10935,c:"var(--z5)",d:"The frontier: reinforcement learning, post-training and reasoning models, systems at scale, agents, interpretability, safety, learning theory and, finally, your own research."}
];
const RANKS=[[0,"Snorkeler","Still at the surface."],[50,"Free diver","First breath held."],[200,"Scuba diver","The Sunlit zone is behind you."],[600,"Rescue diver","Halfway through the Twilight zone."],[1000,"Technical diver","Below the reach of sunlight."],[2500,"Saturation diver","Living under pressure."],[4000,"Submersible pilot","Classical AI and ML conquered."],[6000,"Bathyscaphe","Deep learning conquered."],[8500,"Abyssal","Deep in the frontier."],[10935,"Leviathan","Every course, exam and project cleared. Challenger Deep."]];
const C=(window.DE&&DE.courses)||[];
C.sort((a,b)=>a.zone-b.zone||(a.order||0)-(b.order||0));
const CB={},MB={},MC={},EX={};
for(const c of C){CB[c.id]=c;c.modules.forEach((m,i)=>{MB[m.id]=m;MC[m.id]=c;m.idx=i;(m.ex||[]).forEach((e,j)=>{e.id=m.id+"."+j;e.home={m:m.id,c:c.id};EX[e.id]=e})});
  if(c.exam)(c.exam.problems||[]).forEach((e,j)=>{e.id=c.id+".x"+j;e.home={x:c.id,c:c.id};EX[e.id]=e})}

/* ================= state ================= */
const KEY="deepend.v2";
const blank=()=>({v:2,ex:{},mod:{},exam:{},proj:{},code:{},days:{},settings:{strict:true},seen:0});
let S=blank();
try{const o=JSON.parse(localStorage.getItem(KEY)||"null");if(o&&o.v===2)S=Object.assign(blank(),o)}catch(e){}
let saveT=0;
function save(){clearTimeout(saveT);saveT=setTimeout(()=>{try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){toast("Couldn't save: this browser's storage is full or blocked.")}},150);if(typeof gistSoon==="function")try{gistSoon()}catch(e){}}
function bump(){const k=dkey();S.days[k]=(S.days[k]||0)+1;save()}
const ms=id=>S.mod[id]||(S.mod[id]={read:{}});

/* ================= progress ================= */
function exCredit(id){const r=S.ex[id];if(!r||r.ok==null)return null;return typeof r.ok==="number"?r.ok:(r.ok?1:0)}
function setScore(list){let got=0,ans=0;for(const e of list){const c=exCredit(e.id);if(c!=null){ans++;got+=c}}return{got,ans,n:list.length,p:list.length?got/list.length:1}}
function modStat(m){
  const s=S.mod[m.id]||{read:{}};
  const req=(m.read||[]).map((r,i)=>[r,i]).filter(([r])=>r.req);
  const crit=[];
  crit.push({k:"brief",label:"Work through the briefing",ok:!!s.brief});
  if(req.length)crit.push({k:"read",label:`Finish the required reading (${req.filter(([r,i])=>s.read&&s.read[i]).length}/${req.length})`,ok:req.every(([r,i])=>s.read&&s.read[i])});
  if(m.ex&&m.ex.length){const sc=setScore(m.ex);crit.push({k:"probs",label:`Score 80% on the problem set (${sc.ans<sc.n?sc.ans+"/"+sc.n+" answered":pct(sc.p)})`,ok:sc.ans===sc.n&&sc.p>=.8-1e-9,sc})}
  if(m.lab)crit.push({k:"lab",label:"Pass the lab's tests",ok:!!s.lab});
  const met=crit.filter(c=>c.ok).length;
  const started=met>0||(m.ex||[]).some(e=>S.ex[e.id]&&S.ex[e.id].ok!=null)||!!(s.read&&Object.values(s.read).some(Boolean));
  return{crit,met,frac:crit.length?met/crit.length:1,cleared:met===crit.length,started};
}
function examStat(c){const e=S.exam[c.id]||{};const ps=(c.exam&&c.exam.problems)||[];const sc=setScore(ps);return{sc,best:e.best||0,passed:(e.best||0)>=.8-1e-9}}
function projStat(c){const p=S.proj[c.id]||{};return{done:!!p.done,ticks:p.rubric||{}}}
function courseStat(c){
  const mods=c.modules.map(modStat);const mc=mods.filter(x=>x.cleared).length;
  const ex=examStat(c),pr=projStat(c);
  const units=c.modules.length+2;
  const done=mods.reduce((a,x)=>a+x.frac,0)+(ex.passed?1:0)+(pr.done?1:0);
  return{mods,mc,ex,pr,units,done,frac:done/units,cleared:mc===c.modules.length&&ex.passed&&pr.done,started:mods.some(x=>x.started)||ex.best>0};
}
let CS={};
function recompute(){CS={};for(const c of C)CS[c.id]=courseStat(c)}
const strict=()=>S.settings.strict!==false;
function courseLocked(c){if(!strict())return false;return(c.prereq||[]).some(p=>CB[p]&&!CS[p].cleared)}
function modLocked(m){if(!strict())return false;const c=MC[m.id];if(courseLocked(c))return true;return m.idx>0&&!CS[c.id].mods[m.idx-1].cleared}
function finalLocked(c){if(!strict())return false;return courseLocked(c)||CS[c.id].mc<c.modules.length}
function zoneStat(z){const cs=C.filter(c=>c.zone===z+1);let u=0,d=0;for(const c of cs){u+=CS[c.id].units;d+=CS[c.id].done}return{u,d,f:u?d/u:0,courses:cs}}
function depth(){let m=0;ZONES.forEach((Z,z)=>{const s=zoneStat(z);m+=(Z.b-Z.a)*s.f});return m}
function rank(d){let r=RANKS[0];for(const x of RANKS)if(d>=x[0]-0.5)r=x;return r}
function streak(){let n=0,t=dayNum();const has=k=>S.days[k]>0;const keyFor=dn=>dkey(dn*DAY+12*36e5);
  if(!has(keyFor(t)))t--;while(has(keyFor(t))){n++;t--}return n}
function dueList(){const t=dayNum();return Object.entries(S.ex).filter(([id,r])=>EX[id]&&r.srs&&r.srs.due<=t).map(([id])=>id)}
function nextUp(){
  for(const c of C){const cs=CS[c.id];if(cs.cleared||courseLocked(c))continue;
    for(const m of c.modules){const st=cs.mods[m.idx];if(st.cleared)continue;if(modLocked(m))break;
      const k=st.crit.find(x=>!x.ok).k;const tab={brief:"brief",read:"read",probs:"probs",lab:"lab"}[k];
      return{c,m,href:`#/m/${m.id}/${tab}`,what:st.crit.find(x=>!x.ok).label.replace(/\s*\(.*\)$/,""),frac:st.frac}}
    if(!cs.ex.passed&&c.exam)return{c,href:`#/x/${c.id}`,what:"Sit the final exam",title:c.title+": final exam"};
    if(!cs.pr.done&&c.project)return{c,href:`#/p/${c.id}`,what:"Build the capstone project",title:c.project.title};
  }
  return null;
}

/* ================= SRS ================= */
function srs(id,q){
  const r=S.ex[id]||(S.ex[id]={});const s=r.srs||{ivl:0,ease:2.5,reps:0};
  if(q<3){s.reps=0;s.ivl=1}else{s.reps++;s.ivl=s.reps===1?2:s.reps===2?6:Math.round(s.ivl*s.ease)}
  s.ease=Math.max(1.3,s.ease+(0.1-(5-q)*(0.08+(5-q)*0.02)));s.due=dayNum()+s.ivl;r.srs=s;
}

/* ================= numeric answers ================= */
function evalNum(str){
  let s=String(str).trim().toLowerCase().replace(/\s+/g,"").replace(/×/g,"*").replace(/−/g,"-").replace(/,/g,"");
  if(!s)return NaN;
  if(/%$/.test(s))s="("+s.slice(0,-1)+")/100";
  if(!/^(?:\d|\.|e(?=[-+]?\d)|[-+*/()^]|sqrt|pi|ln|log2|log10|log|exp)+$/.test(s))return NaN;
  s=s.replace(/\^/g,"**").replace(/sqrt/g,"Math.sqrt").replace(/pi/g,"Math.PI").replace(/log2/g,"Math.LOG2").replace(/log10/g,"Math.LOG10").replace(/\bln|log(?![12A-Z])/g,"Math.log").replace(/LOG2/g,"log2").replace(/LOG10/g,"log10").replace(/exp/g,"Math.exp");
  try{const v=Function('"use strict";return('+s+")")();return typeof v==="number"?v:NaN}catch(e){return NaN}
}
const numOk=(e,v)=>{const tol=e.tol!=null?e.tol:Math.max(1e-9,0.005*Math.abs(e.a));return Math.abs(v-e.a)<=tol+1e-12};

/* ================= exercises ================= */
const LET="ABCDEFGH";
function perm(n){const a=[...Array(n).keys()];for(let i=n-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const kindName={mc:"Multiple choice",multi:"Select all that apply",num:"Numerical answer",proof:"Proof or derivation"};
let RV={};               // transient review answers
function exView(e,num,mode){
  const rv=mode==="review";const r=rv?(RV[e.id]||(RV[e.id]={})):(S.ex[e.id]||{});
  let body="";const done=r.ok!=null;
  if(e.t==="mc"||e.t==="multi"){
    if(!r.perm||r.perm.length!==e.o.length){r.perm=perm(e.o.length);if(!rv){S.ex[e.id]=Object.assign(S.ex[e.id]||{},{perm:r.perm});save()}}
    const sel=new Set(e.t==="mc"?(r.ans!=null?[r.ans]:[]):(r.ans||r.pick||[]));
    const right=new Set(e.t==="mc"?[e.a]:e.a);
    body=`<div class="opts" role="group">`+r.perm.map((oi,k)=>{let cl="";if(done){if(right.has(oi))cl=sel.has(oi)||e.t==="mc"?"ok":"ok";if(sel.has(oi)&&!right.has(oi))cl="bad";if(e.t==="multi"&&right.has(oi)&&!sel.has(oi))cl="ok"}else if(sel.has(oi))cl="sel";
      return `<button class="opt ${cl}" data-act="${e.t==="mc"?"pick":"tog"}" data-id="${e.id}" data-o="${oi}" data-mode="${mode}" ${done?"disabled":""} aria-pressed="${sel.has(oi)}"><span class="l">${LET[k]}</span><span>${md(e.o[oi]).replace(/^<p>|<\/p>$/g,"")}</span></button>`}).join("")+`</div>`;
    if(e.t==="multi"&&!done)body+=`<div class="row"><button class="btn sm" data-act="mcheck" data-id="${e.id}" data-mode="${mode}">Check answer</button></div>`;
  }else if(e.t==="num"){
    body=`<form class="numin" data-act="ncheck" data-id="${e.id}" data-mode="${mode}"><input type="text" inputmode="decimal" autocomplete="off" aria-label="Your answer" placeholder="A number or expression, e.g. 0.25, 1/4, sqrt(2)" value="${esc(r.raw||"")}" ${done?"disabled":""}>${done?"":`<button class="btn sm" type="submit">Check</button>`}</form>`;
  }else if(e.t==="proof"){
    body=`<div class="proofbox"><textarea data-id="${e.id}" data-act="draft" aria-label="Your attempt" placeholder="Write your attempt here first: on paper is fine too. Then reveal the model solution and grade yourself honestly.">${esc(r.draft||"")}</textarea></div>`;
    if(!r.shown)body+=`<div class="row"><button class="btn sm" data-act="reveal" data-id="${e.id}" data-mode="${mode}">Reveal model solution</button><button class="btn sm quiet ai-only" data-act="critique" data-id="${e.id}">Ask the tutor to critique my attempt</button></div>`;
    else body+=`<div class="sol"><span class="h">Model solution</span><div class="prose">${md(e.sol)}</div></div>
      <div class="grade"><span class="mute small">Grade yourself:</span>${[[1,"Solid: matches the solution"],[.5,"Partial: right idea, gaps"],[0,"Missed it"]].map(([v,l])=>`<button class="btn sm ${r.ok===v?"on":""}" data-act="sgrade" data-id="${e.id}" data-v="${v}" data-mode="${mode}">${l}</button>`).join("")}</div>`;
  }
  let fb="";
  if(done&&e.t!=="proof"){const c=r.ok===true||r.ok===1;
    fb=`<div class="fb ${c?"ok":"bad"}"><span class="h">${c?"Correct.":"Not quite."}${!c&&e.t==="num"?` The answer is ${+e.a.toPrecision(6)}.`:""}</span>${md(e.why||"")}</div>`}
  const ctx=e.home&&e.home.m&&mode==="review"?`<a class="qk" href="#/m/${e.home.m}/brief">${esc(MB[e.home.m].title)}</a>`:`<span class="qk">${kindName[e.t]}</span>`;
  return `<div class="pb" id="q-${e.id.replace(/\./g,"_")}"><div class="qh"><span class="qn">${num}</span>${ctx}</div><div class="q">${md(e.q)}</div>${body}${fb}</div>`;
}
function grade(id,mode,ok,extra){
  const e=EX[id];
  if(mode==="review"){const r=RV[id];Object.assign(r,extra,{ok});srs(id,ok===true||ok===1?4:ok===.5?2:0);bump();save()}
  else{const r=S.ex[id]||(S.ex[id]={});Object.assign(r,extra,{ok,ts:Date.now()});r.n=(r.n||0)+1;srs(id,ok===true||ok===1?4:ok===.5?2:0);examBest(id);bump()}
  rerenderQ(id,mode);
}
function examBest(id){const m=/^(.+)\.x\d+$/.exec(id);if(!m||!CB[m[1]]||!CB[m[1]].exam)return;const sc=setScore(CB[m[1]].exam.problems);if(sc.ans<sc.n)return;const e=S.exam[m[1]]||(S.exam[m[1]]={});e.best=Math.max(e.best||0,sc.p)}
function rerenderQ(id,mode){render(true)}

/* ================= views ================= */
let route=[];
function setNav(){const r=route[0]||"";document.querySelectorAll(".nav a").forEach(a=>a.setAttribute("aria-current",a.dataset.nav===({"":"map",c:"map",m:"map",x:"map",p:"map"}[r]||r)?"page":"false"));
  const d=depth(),rk=rank(d);$("#gd").textContent=fmtM(d);$("#gr").textContent=rk[1];
  const due=dueList().length;$("#revb").textContent=due;$("#revb").hidden=!due}
function crumbs(items){return `<nav class="crumbs" aria-label="Breadcrumb">`+items.map((x,i)=>(i?I.chev:"")+(x[1]?`<a href="${x[1]}">${esc(x[0])}</a>`:`<span>${esc(x[0])}</span>`)).join("")+`</nav>`}
function ticks(c){const cs=CS[c.id];return `<span class="ticks" aria-hidden="true">${cs.mods.map(s=>`<i class="${s.cleared?"f":s.started?"p":""}"></i>`).join("")}<i class="${cs.ex.passed?"x":""}"></i><i class="${cs.pr.done?"x":""}"></i></span>`}

function mapView(){
  const d=depth(),rk=rank(d),nu=nextUp(),due=dueList().length,st=streak();
  const solved=Object.values(S.ex).filter(r=>r.ok===true||r.ok===1).length;
  let h=`<section class="hero"><div class="wrap hgrid"><div><h1>From first principles to the frontier of AI.</h1><p class="sub">${C.length} courses in five depth zones, modelled on the courses taught at MIT, Stanford, Berkeley and Harvard. Every module asks you to read the primary sources, solve problems, prove things and write code. It is supposed to be hard.</p></div>
  <div class="hside">${rampPanel()}<div class="next">${nu?`<p class="lbl">Next dive</p><h2>${esc(nu.m?nu.m.title:nu.title)}</h2><p>${esc(nu.c.code+" "+nu.c.title)}. ${esc(nu.what)}.</p><a class="btn go" href="${nu.href}">${S.seen?"Continue":"Start the descent"}</a>`:`<p class="lbl">Challenger Deep</p><h2>Everything is cleared.</h2><p>There is nothing deeper. Go write the paper.</p>`}
  <div class="stats"><div><b>${fmtM(d)}</b><span>${esc(rk[1])}</span></div><div><b>${st}</b><span>day streak</span></div><div><b>${due}</b><span>reviews due</span></div><div><b>${solved}</b><span>problems solved</span></div></div></div></div></div></section>`;
  h+=`<section class="descent" id="descent"><div class="wrap dgrid"><div class="ruler" id="ruler" aria-hidden="true"></div><div>`;
  ZONES.forEach((Z,z)=>{const zs=zoneStat(z);
    h+=`<section class="zone" data-z="${z}"><div class="zh"><h2>${Z.n}</h2><span class="rng">${Z.a.toLocaleString()}–${Z.b.toLocaleString()} m</span></div><p class="zdesc">${Z.d}</p>${DX.lore[z]?`<details class="lore"><summary><span class="ly">${esc(DX.lore[z].y)}</span><span>${esc(DX.lore[z].t)}</span></summary><div class="prose">${md(DX.lore[z].s)}</div></details>`:""}<div class="zbar" title="${pct(zs.f)} of this zone"><i style="width:${zs.f*100}%"></i></div><ul class="crs">`;
    for(const c of zs.courses){const cs=CS[c.id],lk=courseLocked(c);
      const stt=cs.cleared?"Cleared":lk?"Locked":cs.started?pct(cs.frac):"Not started";
      h+=`<li><a class="cr ${cs.cleared?"cleared":""} ${lk?"locked":""}" href="#/c/${c.id}"><span class="code">${esc(c.code)}</span><h3>${esc(c.title)}</h3><span class="meta">${esc(c.tagline)}</span><span class="side">${ticks(c)}<span class="st ${cs.started&&!cs.cleared?"on":""}">${lk?I.lock+" ":""}${stt}</span></span></a></li>`}
    if(!zs.courses.length)h+=`<li class="mute" style="padding:16px 10px">Courses for this zone are being written.</li>`;
    h+=`</ul></section>`});
  h+=`<div class="floor"><h2>Challenger Deep, 10,935 m</h2><p>The deepest point in the ocean, and the bottom of this map. You reach it only when every module, exam and capstone above is cleared.</p></div></div></div></section>`;
  return h;
}
function placeRuler(){
  const ru=$("#ruler");if(!ru)return;const zs=[...document.querySelectorAll(".zone")];const top0=ru.getBoundingClientRect().top+scrollY;
  let h="";const pos=[];
  zs.forEach((el,z)=>{const t=el.getBoundingClientRect().top+scrollY-top0,b=t+el.offsetHeight;pos.push([t,b]);const Z=ZONES[z];
    h+=`<div class="tick maj" style="top:${t}px"></div><div class="m" style="top:${t}px">${Z.a.toLocaleString()} m</div>`;
    for(let k=1;k<5;k++)h+=`<div class="tick" style="top:${t+(b-t)*k/5}px"></div>`});
  const last=pos[pos.length-1];h+=`<div class="tick maj" style="top:${last[1]}px"></div><div class="m" style="top:${last[1]}px">10,935 m</div>`;
  const d=depth();let z=ZONES.findIndex(Z=>d<Z.b);if(z<0)z=ZONES.length-1;const Z=ZONES[z];const y=pos[z][0]+(pos[z][1]-pos[z][0])*Math.min(1,(d-Z.a)/(Z.b-Z.a));
  h+=`<div class="lure" id="lure" style="top:0"><span>You, ${fmtM(d)}</span></div>`;ru.innerHTML=h;
  requestAnimationFrame(()=>requestAnimationFrame(()=>{const l=$("#lure");if(l)l.style.top=y+"px"}));
}


/* ---------- time budget ---------- */
const EXMIN={mc:5,multi:7,num:12,proof:30};
const exMin=e=>e.min||EXMIN[e.t]||8;
const r15=x=>Math.max(15,Math.round(x/15)*15);
function labMin(L){if(!L)return 0;if(L.min)return L.min;const n=(L.solution||"").split("\n").filter(x=>x.trim()).length;return Math.min(180,Math.max(45,r15(30+2.5*n)))}
function briefMin(m){const w=(m.brief||"").split(/\s+/).length;return Math.max(10,Math.round(w/60/5)*5)}
function modTime(m){const rd=m.read||[],sum=a=>a.reduce((s,x)=>s+(x.min||60),0);const b=briefMin(m),r=sum(rd.filter(x=>x.req)),o=sum(rd.filter(x=>!x.req)),p=(m.ex||[]).reduce((a,e)=>a+exMin(e),0),l=labMin(m.lab);return{b,r,p,l,o,t:b+r+p+l}}
const examMin=c=>c.exam?r15(c.exam.problems.reduce((a,e)=>a+exMin(e),0)*1.25+15):0;
const projMin=c=>c.project?(c.project.hours||12)*60:0;
function courseTime(c){const ms=c.modules.map(modTime);const m=ms.reduce((a,x)=>a+x.t,0),o=ms.reduce((a,x)=>a+x.o,0),x=examMin(c),p=projMin(c);return{m,o,x,p,t:m+x+p}}
function dur(min){min=Math.round(min);if(min<60)return min+" min";const h=Math.floor(min/60),r=Math.round((min-h*60)/15)*15;return r===60?(h+1)+" h":r?`${h} h ${r} min`:h+" h"}
const hrs=min=>Math.round(min/60)+" hours";
function courseView(c){
  const cs=CS[c.id],lk=courseLocked(c),Z=ZONES[c.zone-1];
  let h=`<section class="band" style="--zc:${Z.c}"><div class="wrap">${crumbs([["Dive map","#/"],[Z.n,"#/"],[c.code]])}<div class="ph"><span class="code">${esc(c.code)}</span><h1>${esc(c.title)}</h1><p class="sub">${esc(c.tagline)}</p></div></div></section>`;
  h+=`<div class="wrap cgrid"><div>`;
  if(cs.cleared)h+=`<div class="cleared-banner">${I.check}<div><b>Course cleared.</b><div class="mute small">Every module, the final exam and the capstone are done.</div></div></div>`;
  if(lk)h+=`<div class="lockmsg">${I.lock}<div><b>Locked in strict mode.</b> Clear ${c.prereq.filter(p=>!CS[p].cleared).map(p=>`<a href="#/c/${p}">${esc(CB[p].code+" "+CB[p].title)}</a>`).join(" and ")} first. You can still read the briefings and readings here. <a href="#/settings">Strict mode</a> can be turned off in Settings.</div></div>`;
  h+=`<div class="syl">${md(c.intro)}</div>${whyCourse(c)}<ol class="mods">`;
  c.modules.forEach((m,i)=>{const st=cs.mods[i],ml=modLocked(m);
    h+=`<li><a class="mrow ${st.cleared?"cleared":st.started?"started":""} ${whyOf(c)?"hasw":""}" href="#/m/${m.id}/brief"><span class="n">${st.cleared?"✓":i+1}</span><h3>${esc(m.title)}</h3>${whyOf(c)&&whyOf(c).mods[m.id]?`<span class="gives">Gives your capstone: ${esc(whyOf(c).mods[m.id].piece.toLowerCase())}</span>`:""}<span class="meta">${ml&&i>0&&!lk?"Locked until module "+i+" is cleared. ":""}${(T=>`About ${dur(T.t)}: readings ${dur(T.r)}, problems ${dur(T.p)}${T.l?", lab "+dur(T.l):""}`)(modTime(m))}</span><span class="side"><span class="steps">${st.crit.map(x=>`<i class="${x.ok?"f":""}" title="${esc(x.label)}"></i>`).join("")}</span></span></a></li>`});
  const fl=finalLocked(c);
  if(c.exam)h+=`<li><a class="mrow final ${cs.ex.passed?"cleared":cs.ex.best?"started":""}" href="#/x/${c.id}"><span class="n">${cs.ex.passed?"✓":"X"}</span><h3>Final exam</h3><span class="meta">${plural(c.exam.problems.length,"problem")}, about ${dur(examMin(c))}. Pass at 80%.${cs.ex.best?" Best so far: "+pct(cs.ex.best)+".":""}${fl?" Unlocks when every module is cleared.":""}</span><span class="side"></span></a></li>`;
  if(c.project)h+=`<li><a class="mrow final ${cs.pr.done?"cleared":""}" href="#/p/${c.id}"><span class="n">${cs.pr.done?"✓":"P"}</span><h3>Capstone: ${esc(c.project.title)}</h3><span class="meta">About ${hrs(projMin(c))}. Graded against a rubric you certify yourself.</span><span class="side"></span></a></li>`;
  h+=`</ol></div><aside class="aside">
   <div><h3>Modelled on</h3><ul>${(c.modeled||[]).map(([t,u])=>`<li>${u?`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`:esc(t)}</li>`).join("")}</ul></div>
   <div><h3>Core texts</h3><ul>${(c.texts||[]).map(([t,u])=>`<li>${u?`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`:esc(t)}</li>`).join("")}</ul></div>
   ${c.prereq&&c.prereq.length?`<div><h3>Prerequisites</h3><div class="pills">${c.prereq.map(p=>`<a class="pill ${CS[p].cleared?"ok":"no"}" href="#/c/${p}">${esc(CB[p].code+" "+CB[p].title)}</a>`).join("")}</div></div>`:""}
   ${(T=>`<div><h3>Workload</h3><p style="margin:0">About ${hrs(T.t)} of focused work: ${hrs(T.m)} across the modules, ${dur(T.x)} for the final exam and ${dur(T.p)} for the capstone. The optional readings add another ${hrs(T.o)}.</p><p class="small mute">Estimates assume you are meeting the material for the first time.</p></div>`)(courseTime(c))}
   <div><h3>Progress</h3><div class="meter" style="margin-top:6px"><i style="width:${cs.frac*100}%"></i></div><p class="small mute">${pct(cs.frac)} of this course, ${cs.mc}/${c.modules.length} modules cleared</p></div>
  </aside></div>`;
  return h;
}

const TABS=[["brief","Briefing"],["read","Readings"],["probs","Problem set"],["lab","Lab"]];
function moduleView(m,tab){
  const c=MC[m.id],Z=ZONES[c.zone-1],st=modStat(m),s=S.mod[m.id]||{read:{}},ml=modLocked(m);
  const tabs=TABS.filter(([k])=>k!=="lab"||m.lab).filter(([k])=>k!=="probs"||(m.ex&&m.ex.length));
  if(!tabs.some(t=>t[0]===tab))tab="brief";
  const ok=k=>{const x=st.crit.find(y=>y.k===k);return x?x.ok:true};
  let h=`<section class="band" style="--zc:${Z.c}"><div class="wrap">${crumbs([["Dive map","#/"],[c.code+" "+c.title,"#/c/"+c.id],["Module "+(m.idx+1)]])}<div class="ph" style="padding-bottom:0"><h1>${esc(m.title)}</h1></div>
  <nav class="tabs" aria-label="Module sections">${tabs.map(([k,l],i)=>`<a class="tab ${ok(k)?"done":""}" href="#/m/${m.id}/${k}" aria-current="${k===tab?"page":"false"}"><span class="k">${ok(k)?"✓":i+1}</span>${l}</a>`).join("")}</nav></div></section>`;
  h+=`<div class="wrap mgrid"><div>`;
  if(st.cleared&&tab==="brief")h+=`<div class="cleared-banner">${I.check}<div><b>Module cleared.</b><div class="mute small">Its problems stay in your review queue so they don't fade.</div></div></div>`;
  h+=whyModule(m,tab==="brief"||tab==="lab");
  if(tab==="brief"){
    h+=`<article class="prose">${whyLinks(m,md(m.brief))}</article><div class="done-row">${s.brief?`${I.check}<span>You marked the briefing as worked through.</span><button class="btn sm quiet" data-act="unbrief" data-id="${m.id}">Undo</button>`:`<button class="btn go" data-act="brief" data-id="${m.id}">I've worked through the briefing</button><span class="mute small">Work through it with pen and paper, not just your eyes.</span>`}<a class="btn" href="#/m/${m.id}/${tabs[1]?tabs[1][0]:"brief"}" style="margin-left:auto">${tabs[1]?tabs[1][1]:""}</a></div>`;
  }else if(tab==="read"){
    h+=`<div class="prose" style="margin-bottom:10px"><p>Required readings count towards clearing the module. Optional ones go deeper. Tick each one once you have actually read it and worked the examples.</p></div><ul class="rl">`+(m.read||[]).map((r,i)=>`<li><input type="checkbox" id="rd-${i}" data-act="read" data-id="${m.id}" data-i="${i}" ${s.read&&s.read[i]?"checked":""}><div class="t"><label for="rd-${i}" class="sr"></label>${r.u?`<a href="${esc(r.u)}" target="_blank" rel="noopener">${esc(r.t)}</a>`:esc(r.t)}<span class="tag ${r.req?"t-req":"t-opt"}">${r.req?"Required":"Optional"}</span><span class="tm">${dur(r.min||60)}</span></div>${r.note?`<div class="n">${md(r.note).replace(/^<p>|<\/p>$/g,"")}</div>`:""}</li>`).join("")+`</ul>`;
  }else if(tab==="probs"){
    if(ml)h+=lockNote(`Clear module ${m.idx} first. In strict mode modules open in order.`);
    else h+=probSet(m.ex,`m:${m.id}`,"Problem set");
  }else if(tab==="lab"){
    warmLab(m);
    if(ml)h+=lockNote(`Clear module ${m.idx} first. In strict mode modules open in order.`);
    else h+=labView(m);
  }
  h+=`</div><aside class="clear"><h3>To clear this module</h3><ul>${st.crit.map(x=>`<li class="${x.ok?"ok":""}">${x.ok?I.check:I.open}<span>${esc(x.label)}</span></li>`).join("")}</ul>${st.cleared?nextLink(m):""}${budget(m)}${towards(c)}<button class="btn sm quiet divebtn" data-act="dive">${I.dive} Dive mode</button></aside></div>`;
  return h;
}
function budget(m){const T=modTime(m),rows=[["Briefing",T.b],["Required readings",T.r],["Problem set",T.p]].concat(T.l?[["Lab",T.l]]:[]);
  return `<details class="budget"${innerWidth>980?" open":""}><summary><h3>Time budget</h3><span class="bt">${dur(T.t)}</span></summary><div class="bbar" aria-hidden="true">${rows.map(([k,v],i)=>`<i class="b${i}" style="flex:${v}"></i>`).join("")}</div><dl>${rows.map(([k,v],i)=>`<div><dt><i class="b${i}"></i>${k}</dt><dd>${dur(v)}</dd></div>`).join("")}<div class="tot"><dt>Total</dt><dd>${dur(T.t)}</dd></div></dl><p class="small mute">Optional readings add ${dur(T.o)}. These times assume a first encounter. If you already know a reading, tick it and go straight to the problems: the problem set is the real test.</p></details>`}
function nextLink(m){const c=MC[m.id];const n=c.modules[m.idx+1];return n?`<a class="btn go" href="#/m/${n.id}/brief">Next: ${esc(n.title)}</a>`:c.exam?`<a class="btn go" href="#/x/${c.id}">Sit the final exam</a>`:""}
function lockNote(t){return `<div class="lockmsg">${I.lock}<div><b>Locked.</b> ${t} <a href="#/settings">Strict mode</a> can be turned off in Settings.</div></div>`}
function probSet(list,key,label){
  const sc=setScore(list);
  let h=`<div class="score"><div class="meter" aria-label="Score"><i style="width:${sc.p*100}%"></i><span class="thr" style="left:80%"></span></div><b>${pct(sc.p)}</b><span class="mute small">${sc.ans}/${sc.n} answered. Pass mark 80%.</span>${sc.ans?`<button class="btn sm quiet" data-act="retake" data-key="${key}">Retake</button>`:""}</div>`;
  h+=list.map((e,i)=>exView(e,i+1,"set")).join("");
  return h;
}
function labView(m){
  const L=m.lab,code=S.code[m.id]!=null?S.code[m.id]:L.starter,s=S.mod[m.id]||{};
  const runs=(s.runs||0);
  return `<div class="lab"><h2 style="font-size:28px;margin-bottom:12px">${esc(L.title)}</h2><div class="prose">${md(L.prompt)}</div>
  <div class="ed"><div class="edh"><span>Python${L.pkgs&&L.pkgs.length?" with "+L.pkgs.join(", "):""}, running in your browser</span><span>Tab indents. Ctrl+Enter runs the tests.</span></div><textarea id="code" spellcheck="false" autocapitalize="off" autocomplete="off" data-id="${m.id}" aria-label="Code editor">${esc(code)}</textarea></div>
  <div class="labbar"><button class="btn go" data-act="runlab" data-id="${m.id}">Run tests</button><button class="btn" data-act="runonly" data-id="${m.id}">Run without tests</button><button class="btn quiet" data-act="labreset" data-id="${m.id}">Reset to starter code</button>${s.lab||runs>=3?`<button class="btn quiet" data-act="labsol" data-id="${m.id}">Show reference solution</button>`:`<span class="mute small">The reference solution unlocks after 3 test runs.</span>`}</div>
  <div class="out" id="out" aria-live="polite">${s.lab?'<span class="p">Passed. All tests green.</span>':"Output appears here."}</div>${s.lab?labShip(m):""}<div id="sol"></div></div>`;
}
function examView(c){
  const Z=ZONES[c.zone-1],cs=CS[c.id],fl=finalLocked(c);
  let h=`<section class="band" style="--zc:${Z.c}"><div class="wrap">${crumbs([["Dive map","#/"],[c.code+" "+c.title,"#/c/"+c.id],["Final exam"]])}<div class="ph"><h1>${esc(c.title)}: final exam</h1><p class="sub">${esc((c.exam.intro)||"Closed book. Answer every problem, then check your score. Pass at 80%. You can retake it, with the options reshuffled.")}</p></div></div></section><div class="wrap" style="max-width:900px;padding-top:30px;padding-bottom:80px">`;
  if(cs.ex.passed)h+=`<div class="cleared-banner">${I.check}<div><b>Exam passed, best score ${pct(cs.ex.best)}.</b></div></div>`;
  h+=fl?lockNote("Clear every module of this course first."):probSet(c.exam.problems,`x:${c.id}`,"Exam");
  return h+`</div>`;
}
function projectView(c){
  const Z=ZONES[c.zone-1],P=c.project,ps=S.proj[c.id]||{rubric:{}},fl=finalLocked(c);
  const all=P.rubric.every((x,i)=>ps.rubric&&ps.rubric[i]);
  let h=`<section class="band" style="--zc:${Z.c}"><div class="wrap">${crumbs([["Dive map","#/"],[c.code+" "+c.title,"#/c/"+c.id],["Capstone"]])}<div class="ph"><h1>${esc(P.title)}</h1></div></div></section><div class="wrap mgrid"><div><article class="prose">${md(P.brief)}</article>${shipPanel(c)}</div>
  <aside class="clear"><h3>Rubric</h3><p class="small mute" style="margin-top:0">Tick a line only when your work meets it. Nobody checks but you.</p><ul>${P.rubric.map((r,i)=>`<li class="${ps.rubric&&ps.rubric[i]?"ok":""}"><input type="checkbox" style="width:20px;height:20px;accent-color:var(--lum);flex:none" data-act="rub" data-id="${c.id}" data-i="${i}" ${ps.rubric&&ps.rubric[i]?"checked":""} ${fl?"disabled":""} aria-label="${esc(r)}"><span>${esc(r)}</span></li>`).join("")}</ul>
  <ul style="margin-top:6px;border-top:1px solid var(--line);padding-top:6px"><li class="${GH(ps.link)?"ok":""}">${GH(ps.link)?I.check:I.open}<span>${GH(ps.link)?`<a href="${esc(ps.link.trim())}" target="_blank" rel="noopener">Public repository linked</a>`:"Link a public GitHub repository (below the brief)"}</span></li></ul>
  ${ps.done?`<p style="margin:14px 0 0">${I.check} Capstone complete.</p><button class="btn sm quiet" data-act="pundo" data-id="${c.id}">Mark as not complete</button>`:`<button class="btn go" data-act="pdone" data-id="${c.id}" ${all&&!fl&&GH(ps.link)?"":"disabled"}>Mark the capstone complete</button>${fl?'<p class="small mute">Unlocks when every module is cleared.</p>':""}`}</aside></div>`;
  return h;
}
/* ================= portfolio ================= */
const GH=u=>/^https:\/\/(gist\.)?github\.com\/[A-Za-z0-9-]+(\/[A-Za-z0-9._-]+)?(\/\S*)?$/.test(String(u||"").trim());
const slug=s=>String(s).toLowerCase().replace(/[^a-z0-9]+/g,"-").replace(/^-+|-+$/g,"");
const pf=()=>S.pf||(S.pf={user:"",labs:""});
const ghUser=()=>String(pf().user||"").trim().replace(/^@/,"").replace(/[^A-Za-z0-9-]/g,"");
const cCode=c=>c.code.toLowerCase().replace(/\s+/g,"");
const capRepo=c=>"deep-end-"+cCode(c)+"-"+slug(c.project.title).split("-").slice(0,5).join("-");
const courseDir=c=>cCode(c)+"-"+slug(c.title).split("-").slice(0,4).join("-");
const labMod=m=>m.id+"_"+slug(m.title).split("-").slice(0,4).join("_");
const LABS_REPO="deep-end-labs";
const newRepoUrl=(name,desc)=>"https://github.com/new?"+new URLSearchParams({name,description:desc,visibility:"public",...(ghUser()?{owner:ghUser()}:{})});
function capReadme(c){const P=c.project,ps=S.proj[c.id]||{},rb=ps.rubric||{};
  return `# ${P.title}

Capstone project for **${c.code} ${c.title}**, part of the Deep End AI curriculum.

## What I built

<!-- One paragraph: the system, the data, the scale, and the headline result. -->

## Requirements

${P.rubric.map((r,i)=>`- [${rb[i]?"x":" "}] ${r}`).join("\n")}

## Results

| Experiment | Metric | Result |
|---|---|---|
|  |  |  |

<!-- Add plots in a figures/ folder and embed them here. -->

## What I learned

<!-- Three to five concrete lessons, each tied to a result above. -->

## Reproduce

\`\`\`bash
pip install -r requirements.txt
python main.py
\`\`\`

## References

${(c.texts||[]).map(t=>`- [${t[0]}](${t[1]})`).join("\n")}
`}
function labFile(m){const c=MC[m.id],L=m.lab,code=S.code[m.id]!=null?S.code[m.id]:L.starter,s=S.mod[m.id]||{};
  return `r"""${c.code} ${c.title}
Module ${m.idx+1}: ${m.title}
${L.title}
${s.lab?"Tests passed on "+dkey(s.lab):"Tests not yet passed"}. Run: python test_${m.id}.py
"""
${code.replace(/\s+$/,"")}
`}
function labTest(m){return `import pathlib
__src__ = pathlib.Path(__file__).with_name("${labMod(m)}.py").read_text()
from ${labMod(m)} import *  # noqa: E402,F401,F403

${m.lab.tests.replace(/\s+$/,"")}
`}
function passedLabs(){const out=[];for(const c of C)for(const m of c.modules)if(m.lab&&S.mod[m.id]&&S.mod[m.id].lab)out.push(m);return out}
function labsReadme(){const ls=passedLabs(),u=ghUser(),base=pf().labs&&GH(pf().labs)?pf().labs.replace(/\/$/,""):u?`https://github.com/${u}/${LABS_REPO}`:"";
  let t=`# Deep End labs

My solutions to the programming labs of the Deep End AI curriculum. Every file here passed the lab's test suite in the browser; each folder holds my code and the tests it passes.

\`\`\`bash
pip install -r requirements.txt
cd <folder> && python test_<lab>.py
\`\`\`

| Course | Lab | Passed |
|---|---|---|
`;
  for(const m of ls){const c=MC[m.id],p=courseDir(c)+"/"+labMod(m)+".py";t+=`| ${c.code} | [${m.lab.title.replace(/^Lab:\s*/,"").replace(/^./,x=>x.toUpperCase())}](${base?base+"/blob/main/"+p:p}) | ${dkey(S.mod[m.id].lab)} |\n`}
  return t}
function profileMd(){const d=depth(),rk=rank(d),cl=C.filter(c=>CS[c.id].cleared),caps=C.filter(c=>c.project&&S.proj[c.id]&&GH(S.proj[c.id].link)),ls=passedLabs(),u=ghUser();
  const labsUrl=pf().labs&&GH(pf().labs)?pf().labs:u?`https://github.com/${u}/${LABS_REPO}`:"";
  let t=`## Deep End AI curriculum

**${rk[1]}**, ${fmtM(d)} down. ${cl.length} of ${C.length} courses cleared, ${ls.length} labs passed${labsUrl?` ([code](${labsUrl}))`:""}.

`;
  if(caps.length)t+=`### Capstone projects

${caps.map(c=>`- [${c.project.title}](${S.proj[c.id].link.trim()}): ${c.code} ${c.title}${S.proj[c.id].done?"":" (in progress)"}`).join("\n")}

`;
  if(cl.length)t+=`### Courses cleared

${cl.map(c=>`- ${c.code} ${c.title}`).join("\n")}
`;
  return t}
const CRCT=(()=>{const t=new Uint32Array(256);for(let n=0;n<256;n++){let c=n;for(let k=0;k<8;k++)c=c&1?0xEDB88320^(c>>>1):c>>>1;t[n]=c>>>0}return t})();
function crc32(b){let c=0xFFFFFFFF;for(let i=0;i<b.length;i++)c=CRCT[(c^b[i])&255]^(c>>>8);return(c^0xFFFFFFFF)>>>0}
function zipBlob(files){const enc=new TextEncoder(),parts=[],cd=[];let off=0;const d=new Date();
  const tm=(d.getHours()<<11)|(d.getMinutes()<<5)|(d.getSeconds()>>1),dt=((d.getFullYear()-1980)<<9)|((d.getMonth()+1)<<5)|d.getDate();
  for(const f of files){const nm=enc.encode(f.name),da=enc.encode(f.data),crc=crc32(da);
    const h=new DataView(new ArrayBuffer(30));[[0,0x04034b50,4],[4,20],[6,0x0800],[8,0],[10,tm],[12,dt],[14,crc,4],[18,da.length,4],[22,da.length,4],[26,nm.length],[28,0]].forEach(([o,v,n])=>n===4?h.setUint32(o,v,true):h.setUint16(o,v,true));
    const c=new DataView(new ArrayBuffer(46));[[0,0x02014b50,4],[4,20],[6,20],[8,0x0800],[10,0],[12,tm],[14,dt],[16,crc,4],[20,da.length,4],[24,da.length,4],[28,nm.length],[30,0],[32,0],[34,0],[36,0],[38,0,4],[42,off,4]].forEach(([o,v,n])=>n===4?c.setUint32(o,v,true):c.setUint16(o,v,true));
    parts.push(h,nm,da);cd.push(c,nm);off+=30+nm.length+da.length}
  const size=cd.reduce((a,x)=>a+x.byteLength,0),e=new DataView(new ArrayBuffer(22));
  [[0,0x06054b50,4],[8,files.length],[10,files.length],[12,size,4],[16,off,4]].forEach(([o,v,n])=>n===4?e.setUint32(o,v,true):e.setUint16(o,v,true));
  return new Blob([...parts,...cd,e],{type:"application/zip"})}
function labsZip(){const ls=passedLabs(),pk=new Set();const files=[{name:LABS_REPO+"/README.md",data:labsReadme()}];
  for(const m of ls){const dir=LABS_REPO+"/"+courseDir(MC[m.id])+"/";(m.lab.pkgs||[]).forEach(p=>pk.add(p));files.push({name:dir+labMod(m)+".py",data:labFile(m)},{name:dir+"test_"+m.id+".py",data:labTest(m)})}
  files.push({name:LABS_REPO+"/requirements.txt",data:[...pk].sort().join("\n")+"\n"},{name:LABS_REPO+"/.gitignore",data:"__pycache__/\n*.pyc\n.venv/\n"});
  return zipBlob(files)}
function dl(name,data,type){const blob=data instanceof Blob?data:new Blob([data],{type:type||"text/plain"});const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=name;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),4000)}
function copyText(t,what){(navigator.clipboard?navigator.clipboard.writeText(t):Promise.reject()).then(()=>toast(what+" copied."),()=>toast("Copy failed: select the text and copy it by hand."))}
function shipPanel(c){const P=c.project,ps=S.proj[c.id]||{},name=capRepo(c),ok=GH(ps.link),bad=ps.link&&!ok;
  return `<div class="ship"><h3>Proof on GitHub</h3><p class="small mute">The capstone counts only once its code is public. Nothing here signs in to GitHub: you create the repository, push your work, and paste the link.</p>
  <ol class="shipsteps"><li><span>Create a public repository named</span><div class="repo"><code>${esc(name)}</code><button class="btn sm quiet" data-act="pcopy" data-v="${esc(name)}">Copy</button></div><a class="btn sm" href="${esc(newRepoUrl(name,c.code+" capstone: "+P.title))}" target="_blank" rel="noopener">Create it on GitHub</a></li>
  <li><span>Start from this README, then fill in what you built, your results and what you learned.</span><div class="row" style="margin:8px 0 0"><button class="btn sm" data-act="preadme" data-id="${c.id}">Download README.md</button><button class="btn sm quiet" data-act="preadmecopy" data-id="${c.id}">Copy</button></div></li>
  <li><label for="plink">Paste the repository's link</label><input id="plink" type="text" inputmode="url" data-act="plink" data-id="${c.id}" value="${esc(ps.link||"")}" placeholder="https://github.com/you/${esc(name)}" aria-invalid="${bad?"true":"false"}">${ok?`<p class="small okline">${I.check}<a href="${esc(ps.link.trim())}" target="_blank" rel="noopener">Linked</a>. It appears in your <a href="#/portfolio">portfolio</a>.</p>`:bad?`<p class="small badline">That isn't a github.com link.</p>`:""}</li></ol></div>`}
function labShip(m){const c=MC[m.id],path=LABS_REPO+"/"+courseDir(c)+"/"+labMod(m)+".py",s=S.mod[m.id]||{};
  return `<div class="ship lab-ship"><div><h3>Commit it</h3><p class="small mute">Passing code belongs in your labs repository at <code>${esc(path)}</code>, next to the tests it passes. The <a href="#/portfolio">portfolio</a> page bundles every passed lab into one ready-to-push folder.</p></div><div class="row"><button class="btn sm" data-act="labdl" data-id="${m.id}">Download ${esc(labMod(m))}.py</button><button class="btn sm quiet" data-act="labtdl" data-id="${m.id}">Download its tests</button></div></div>`}
function portfolioView(){const P=pf(),u=ghUser(),caps=C.filter(c=>c.project),ls=passedLabs();
  const linked=caps.filter(c=>S.proj[c.id]&&GH(S.proj[c.id].link)),done=caps.filter(c=>S.proj[c.id]&&S.proj[c.id].done&&GH(S.proj[c.id].link));
  const labsUrl=P.labs&&GH(P.labs)?P.labs.trim():"";
  let h=`<section class="band" style="--zc:var(--z2)"><div class="wrap"><div class="ph"><h1>Portfolio</h1><p class="sub">Proof of work. Every capstone lives in its own public repository and every passed lab goes into one labs repository, so anyone can read the code behind the depth gauge.</p></div></div></section><div class="wrap lg">
  <div class="big"><div><b>${done.length}<small style="font-size:22px;color:var(--mute)">/${caps.length}</small></b><span>capstones shipped</span></div><div><b>${linked.length}</b><span>capstone repositories linked</span></div><div><b>${ls.length}</b><span>labs passed and ready to commit</span></div></div>
  <div class="sec form" style="max-width:none"><h2>Your GitHub</h2><div class="pfgrid"><div><label for="ghuser">GitHub username</label><input id="ghuser" type="text" data-act="ghuser" value="${esc(P.user||"")}" placeholder="octocat" autocomplete="off" spellcheck="false"><p class="small mute">Used only to fill in links. Stored in this browser.</p></div>
  <div><label for="ghlabs">Labs repository link</label><input id="ghlabs" type="text" inputmode="url" data-act="ghlabs" value="${esc(P.labs||"")}" placeholder="https://github.com/${esc(u||"you")}/${LABS_REPO}" aria-invalid="${P.labs&&!labsUrl?"true":"false"}">${labsUrl?`<p class="small okline">${I.check}<a href="${esc(labsUrl)}" target="_blank" rel="noopener">Linked</a></p>`:P.labs?`<p class="small badline">That isn't a github.com link.</p>`:`<p class="small mute"><a href="${esc(newRepoUrl(LABS_REPO,"My solutions to the Deep End AI curriculum labs"))}" target="_blank" rel="noopener">Create ${LABS_REPO} on GitHub</a></p>`}</div></div></div>
  <div class="sec"><h2>Capstones</h2><ul class="pfl">${caps.map(c=>{const ps=S.proj[c.id]||{},ok=GH(ps.link),st=ps.done&&ok?"Shipped":ps.done?"Complete, not linked":ok?"Repository linked":"Not started";
    return `<li class="${ps.done&&ok?"got":ok?"half":""}"><span class="code">${esc(c.code)}</span><div class="t"><a href="#/p/${c.id}">${esc(c.project.title)}</a><span class="mute small">${ok?`<a href="${esc(ps.link.trim())}" target="_blank" rel="noopener">${esc(ps.link.trim().replace(/^https:\/\//,""))}</a>`:"Suggested repository: <code>"+esc(capRepo(c))+"</code>"}</span></div><span class="st ${ok?"on":""}">${st}</span></li>`}).join("")}</ul></div>
  <div class="sec"><h2>Labs repository</h2><p class="mute" style="max-width:66ch">One download holds every lab you have passed: your code, the tests it passes, a README indexing them and a requirements file. Unzip it, then push the folder, or drag its contents onto the repository's Upload files page on github.com.</p>
  <div class="row"><button class="btn go" data-act="labszip" ${ls.length?"":"disabled"}>Download ${LABS_REPO}.zip (${ls.length} lab${ls.length===1?"":"s"})</button></div>
  <pre class="pfcmd"><code>cd ${LABS_REPO}
git init &amp;&amp; git add . &amp;&amp; git commit -m "Deep End labs"
git branch -M main
git remote add origin https://github.com/${esc(u||"you")}/${LABS_REPO}.git
git push -u origin main</code></pre></div>
  <div class="sec"><h2>Profile summary</h2><p class="mute" style="max-width:66ch">Paste this into your GitHub profile README (a repository named after your username) or a CV. It lists only what you have linked or cleared.</p><textarea class="pfmd" readonly rows="12" aria-label="Profile summary in Markdown">${esc(profileMd())}</textarea><div class="row"><button class="btn" data-act="pfcopy">Copy Markdown</button><button class="btn quiet" data-act="pfdl">Download as .md</button></div></div>`;
  return h+`</div>`}

let rvQueue=null,rvKind="due";
function reviewView(){
  const warm=route[1]==="warm";if(!rvQueue||rvKind!==(warm?"warm":"due")){rvKind=warm?"warm":"due";rvQueue=warm?warmIds():dueList().sort(()=>Math.random()-.5);RV={};if(warm){const k=lastActive();if(k){S.rampOff=k;save()}}}
  const pending=rvQueue.filter(id=>!RV[id]||RV[id].ok==null);
  const doneN=rvQueue.length-pending.length;
  let h=`<section class="band" style="--zc:var(--z3)"><div class="wrap"><div class="ph">${warm?`<h1>Warm-up</h1><p class="sub">A few problems you have met before, from where you left off. Take your time; nothing here is scored against you.</p>`:`<h1>Review</h1><p class="sub">Spaced repetition over every problem you have answered. Miss one and it comes back tomorrow; get it right and the gap grows. Ten minutes a day keeps the shallow zones from silting up.</p>`}</div></div></section><div class="wrap rv">`;
  if(!rvQueue.length){h+=`<p class="empty">Nothing is due. Problems you answer join this queue automatically and resurface on a schedule. ${Object.keys(S.ex).length?"Come back tomorrow.":"Solve a problem set to start it."}</p>`;return h+`</div>`}
  h+=`<div class="rvh"><b>${doneN} of ${rvQueue.length} ${warm?"done":"reviewed today"}</b><div class="meter" style="max-width:300px"><i style="width:${doneN/rvQueue.length*100}%"></i></div></div>`;
  const cur=rvQueue.find(id=>RV[id]&&RV[id].ok!=null&&RV[id].cur)||null;
  const show=cur||pending[0];
  if(show){RV[show]=RV[show]||{};RV[show].cur=true;h+=exView(EX[show],doneN+(cur?0:1),"review");
    if(RV[show].ok!=null)h+=`<div class="row"><button class="btn go" data-act="rvnext" data-id="${show}">${pending.length?"Next":"Finish"}</button></div>`}
  else h+=warm?`<p class="empty">Warmed up. <a href="#/">Back to the dive map</a>.</p>`:`<p class="empty">Done for today. ${rvQueue.length} problems reviewed.</p>`;
  return h+`</div>`;
}
let libQ="",libF="all";
function libraryView(){
  let h=`<section class="band" style="--zc:var(--z2)"><div class="wrap"><div class="ph"><h1>Library</h1><p class="sub">Every reading in the curriculum in one place: textbooks, papers, lecture series and notes, in the order the courses assign them.</p></div></div></section><div class="wrap lib">
  <div class="filters"><input type="search" id="libq" placeholder="Search titles and authors" value="${esc(libQ)}" aria-label="Search readings"><div class="seg" role="group" aria-label="Filter">${[["all","All"],["req","Required"],["todo","Not yet read"],["done","Read"]].map(([k,l])=>`<button data-act="libf" data-f="${k}" aria-pressed="${libF===k}">${l}</button>`).join("")}</div></div>`;
  const q=libQ.toLowerCase();let total=0,read=0;
  for(const c of C){let rows="";
    for(const m of c.modules)(m.read||[]).forEach((r,i)=>{const done=!!(S.mod[m.id]&&S.mod[m.id].read&&S.mod[m.id].read[i]);total++;if(done)read++;
      if(q&&!(r.t+" "+(r.note||"")).toLowerCase().includes(q))return;if(libF==="req"&&!r.req)return;if(libF==="todo"&&done)return;if(libF==="done"&&!done)return;
      rows+=`<li><input type="checkbox" data-act="read" data-id="${m.id}" data-i="${i}" ${done?"checked":""} aria-label="Mark as read"><div class="t">${r.u?`<a href="${esc(r.u)}" target="_blank" rel="noopener">${esc(r.t)}</a>`:esc(r.t)}<span class="tag ${r.req?"t-req":"t-opt"}">${r.req?"Required":"Optional"}</span></div><div class="n"><a href="#/m/${m.id}/read" style="color:inherit">${esc(m.title)}</a></div></li>`});
    if(rows)h+=`<div class="libc"><span class="code">${esc(c.code)}</span><h2>${esc(c.title)}</h2></div><ul class="rl">${rows}</ul>`}
  return h.replace('<div class="filters">',`<p class="mute" style="margin:0 0 14px">${read} of ${total} readings done.</p><div class="filters">`)+`</div>`;
}
function logView(){
  const d=depth(),rk=rank(d),st=streak();
  const ex=Object.values(S.ex).filter(r=>r.ok!=null);const right=ex.filter(r=>r.ok===true||r.ok===1).length;
  const labs=Object.values(S.mod).filter(m=>m.lab).length;const mods=C.reduce((a,c)=>a+CS[c.id].mc,0),allm=C.reduce((a,c)=>a+c.modules.length,0);
  const courses=C.filter(c=>CS[c.id].cleared).length;
  let h=`<section class="band" style="--zc:var(--z4)"><div class="wrap"><div class="ph"><h1>Logbook</h1><p class="sub">Your dive record. Depth only moves when you clear real work, so it's an honest number.</p></div></div></section><div class="wrap lg">
  <div class="big"><div class="l"><b>${fmtM(d)}</b><span>${esc(rk[1])}</span></div><div><b>${st}</b><span>day streak</span></div><div><b>${mods}<small style="font-size:22px;color:var(--mute)">/${allm}</small></b><span>modules cleared</span></div><div><b>${courses}<small style="font-size:22px;color:var(--mute)">/${C.length}</small></b><span>courses cleared</span></div><div><b>${right}</b><span>problems solved${ex.length?", "+pct(right/ex.length)+" accuracy":""}</span></div><div><b>${labs}</b><span>labs passed</span></div></div>`;
  h+=`<div class="sec"><h2>Dive log</h2>${heat()}</div>`;
  h+=`<div class="sec"><h2>Depth by zone</h2>${ZONES.map((Z,z)=>{const s=zoneStat(z);return `<div class="zp"><span>${Z.n}</span><div class="meter"><i style="width:${s.f*100}%"></i></div><span class="mute">${pct(s.f)}</span></div>`}).join("")}</div>`;
  h+=dkSection();
  h+=`<div class="sec"><h2>Ranks</h2><ul class="ranks">${RANKS.map(r=>`<li class="${d>=r[0]-.5?"got":""} ${r===rk?"now":""}"><b>${r[1]}</b>${r[0].toLocaleString()} m. ${r[2]}</li>`).join("")}</ul></div>`;
  h+=`<div class="sec"><h2>Back up or move your progress</h2><p class="mute" style="max-width:62ch">Progress lives in this browser only. Download a backup file to keep it safe or to move it to another device, then restore it there.</p><div class="row"><button class="btn" data-act="export">Download backup file</button><label class="btn" style="margin:0">Restore from a backup file<input type="file" accept="application/json,.json" id="imp" hidden></label></div></div>`;
  return h+`</div>`;
}
function heat(){const t=dayNum();const start=t-7*26-((new Date().getDay()));let h=`<div class="heat" role="img" aria-label="Activity over the last 26 weeks">`;
  for(let dn=start;dn<=t;dn++){const k=dkey(dn*DAY+12*36e5),v=S.days[k]||0;const l=v===0?"":v<4?"l1":v<10?"l2":v<20?"l3":"l4";h+=`<i class="${l}" title="${k}: ${v} actions"></i>`}
  return h+`</div><p class="small mute">Each square is a day. Brighter means more problems, labs and readings cleared.</p>`}
function settingsView(){
  return `<section class="band" style="--zc:var(--z3)"><div class="wrap"><div class="ph"><h1>Settings</h1></div></div></section><div class="wrap form" style="padding-top:20px;padding-bottom:80px">
  ${lookPanel()}
  <div style="border-top:1px solid var(--line);padding-top:16px;margin-top:24px"></div><label class="switch"><input type="checkbox" data-act="strict" ${strict()?"checked":""}><span><b>Strict mode</b><br><span class="mute">Courses open only after their prerequisites are cleared, modules open in order, and finals open only after every module is cleared. Turn it off to roam freely; your depth still only counts cleared work.</span></span></label>
  <label class="switch"><input type="checkbox" data-act="divemode" ${dive()?"checked":""}><span><b>Dive mode</b> <span class="tag t-opt">Experimental</span><br><span class="mute">Hides the navigation, sidebars and everything else except the work in front of you, and dims the water. Press Esc, or the Surface button, to come back up. You can also switch it on from any module.</span></span></label>
  <div style="border-top:1px solid var(--line);padding-top:16px;margin-top:8px"><h2 style="font-size:24px">Optional AI tutor</h2><p class="mute">Deep End is complete without it. With a free Gemini key, a tutor drawer opens on any page and can critique your written proofs. Treat everything it says as a claim to verify.</p>
  <ol class="mute"><li>Open <a href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">Google AI Studio</a> and create an API key.</li><li>Paste it below. It is stored only in this browser and sent only to Google.</li></ol>
  <label for="gkey">Gemini API key</label><input id="gkey" type="password" autocomplete="off" spellcheck="false" placeholder="Paste your key" value="${esc(G.key)}">
  ${G.models&&G.models.length?`<label for="gmodel">Model</label><select id="gmodel" data-act="gmodel">${G.models.map(m=>`<option ${m===G.model?"selected":""}>${esc(m)}</option>`).join("")}</select>`:""}
  <div class="row"><button class="btn go" data-act="gsave">${G.key?"Reconnect":"Save and connect"}</button>${G.key?'<button class="btn" data-act="gdel">Remove key</button>':""}<span id="gstat" class="mute small">${G.key&&G.model?"Connected, model "+esc(G.model):""}</span></div></div>
  ${gistPanel()}
  <div style="border-top:1px solid var(--line);padding-top:16px;margin-top:24px"><h2 style="font-size:24px">Reset</h2><p class="mute">Erase all progress on this device. Download a backup from the Logbook first if you might want it back.</p><button class="btn" data-act="wipe">Erase all progress</button></div></div>`;
}

/* ---------- short-term purpose: module → capstone ---------- */
const WLV={core:"Core of the capstone",direct:"Used directly",base:"Foundation",support:"Supporting",later:"Mostly for later"};
const whyOf=c=>DX.why&&DX.why[c.id];
function whyChain(c,cur){const W=whyOf(c);return `<div class="wchain"><ol class="wparts">${c.modules.map((m,i)=>{const w=W.mods[m.id];return w?`<li class="w-${w.lvl} ${m.id===cur?"cur":""}"><a href="#/m/${m.id}/brief"${m.id===cur?' aria-current="page"':""}><span class="wn">Module ${i+1}</span><span class="wp">${esc(w.piece)}</span></a></li>`:""}).join("")}</ol><span class="weq" aria-hidden="true">=</span><a class="wcap" href="#/p/${c.id}"><span class="wn">Capstone</span><span class="wp">${esc(W.cap)}</span></a></div>`}
function whyCourse(c){const W=whyOf(c);if(!W)return"";
  return `<section class="whyc"><h2>What you're building</h2><p>${esc(W.goal)}</p>${whyChain(c)}<p class="wleg">${Object.entries(WLV).map(([k,v])=>`<span class="w-${k}"><i></i>${v}</span>`).join("")}</p></section>`}
function whyModule(m,full){const c=MC[m.id],W=whyOf(c),w=W&&W.mods[m.id];if(!w)return"";
  if(!full)return `<p class="whymini"><span class="wtag w-${w.lvl}"><i></i>${WLV[w.lvl]}</span> This module gives your capstone: <b>${esc(w.piece.toLowerCase())}</b>. <a href="#/m/${m.id}/brief">Why it matters</a></p>`;
  return `<section class="whym"><div class="whd"><h2>Why this, right now</h2><span class="wtag w-${w.lvl}"><i></i>${WLV[w.lvl]}</span></div>
  <dl><div><dt>After this module you can</dt><dd>${esc(w.now)}</dd></div><div><dt>Then a + b = c</dt><dd>${esc(w.combo)}</dd></div><div><dt>In your capstone</dt><dd>${esc(w.cap)}</dd></div></dl>${whyChain(c,m.id)}</section>`}
function whyLinks(m,html){const c=MC[m.id],W=whyOf(c),w=W&&W.mods[m.id];if(!w||!w.links)return html;
  for(const [hd,t] of Object.entries(w.links)){const e=esc(hd).replace(/[.*+?^${}()|[\]\\]/g,"\\$&");html=html.replace(new RegExp(`(<h([234])>${e}</h\\2>)`),`$1<aside class="clink"><b>Capstone link</b> ${esc(t)}</aside>`)}
  return html}

/* ---------- the Dunning–Kruger curve, modelled honestly ---------- */
const DKP={mu0:.6,k:10,e0:.45,al:.1,efb:.05,g:.25};
function dkMeasure(){const B={},N=Object.keys(EX).length;let att=0,sc=0,tot=0;
  for(const id in EX){const h=EX[id].home,key=h.m||"x"+h.c,b=B[key]||(B[key]={n:0,a:1,b:3});b.n++;
    const cr=exCredit(id);if(cr==null)continue;const tries=Math.max(1,(S.ex[id].n||1));b.a+=cr;b.b+=(1-cr)+(tries-1);att++;sc+=cr;tot+=tries}
  let m=0,v=0;for(const k in B){const b=B[k],w=b.n/N,s=b.a+b.b;m+=w*b.a/s;v+=w*w*b.a*b.b/(s*s*(s+1))}
  const acc=tot>=20?sc/tot:.8;return {m,sd:Math.sqrt(v),x:att/N,N,att,acc,own:tot>=20}}
const dkS=(x,a)=>(1-x)*DKP.g+x*a;
function dkFelt(x,a,fb){const s=dkS(x,a),e=fb?DKP.efb:DKP.e0-DKP.al*s,ne=x*DKM.N*(1-2*e)**2;return (DKP.k*DKP.mu0+ne*s)/(DKP.k+ne)}
const dkPop=x=>.12+.78*Math.exp(-(((x-.08)/.07)**2))+.65/(1+Math.exp(-(x-.6)/.1));
const Phi=z=>{const t=1/(1+.2316419*Math.abs(z)),d=.3989423*Math.exp(-z*z/2),p=d*t*(.3193815+t*(-.3565638+t*(1.781478+t*(-1.821256+t*1.330274))));return z>0?1-p:p};
let DKM=null;
function dkSection(){const M=DKM=dkMeasure(),a=M.acc,nar=matchMedia("(max-width:600px)").matches,W=760,H=nar?520:400,L=nar?70:56,R=nar?24:150,T=20,Bm=46,pw=W-L-R,ph=H-T-Bm;
  const X=x=>L+x*pw,Y=y=>T+(1-y)*ph,path=f=>{let d="";for(let i=0;i<=100;i++){const x=i/100;d+=(i?"L":"M")+X(x).toFixed(1)+" "+Y(Math.min(1,Math.max(0,f(x)))).toFixed(1)}return d};
  const lines=[["s-act","Measured, at your pace",x=>dkS(x,a)],["s-fb","Felt, with graded answers",x=>dkFelt(x,a,true)],["s-nofb","Felt, judging yourself",x=>dkFelt(x,a,false)]];
  let s=`<svg class="dkc" viewBox="0 0 ${W} ${H}" role="img" aria-label="Measured skill and modelled self-assessment along the Deep End path">`;
  for(const t of [0,.25,.5,.75,1])s+=`<line class="gr" x1="${L}" x2="${L+pw}" y1="${Y(t)}" y2="${Y(t)}"/><text class="ax" x="${L-10}" y="${Y(t)+4}" text-anchor="end">${t*100}%</text>`;
  for(const t of [0,.25,.5,.75,1])s+=`<text class="ax" x="${X(t)}" y="${H-Bm+22}" text-anchor="middle">${t*100}%</text>`;
  s+=`<text class="ax" x="${L+pw/2}" y="${H-6}" text-anchor="middle">Share of Deep End's problems attempted</text><text class="ax yt" transform="translate(14 ${T+ph/2}) rotate(-90)" text-anchor="middle">Share you'd solve</text>`;
  s+=`<path class="pop" d="${path(dkPop)}"/>`;
  const ends=lines.map(([c,n,f])=>[c,n,Y(f(1))]);ends.push(["s-pop","Internet version",Y(dkPop(1))]);ends.sort((p,q)=>p[2]-q[2]);for(let i=1;i<ends.length;i++)if(ends[i][2]-ends[i-1][2]<17)ends[i][2]=ends[i-1][2]+17;
  for(const [c,n,f] of lines)s+=`<path class="ln ${c}" d="${path(f)}"/>`;
  if(!nar)for(const [c,n,y] of ends)s+=`<text class="dlab ${c}" x="${X(1)+8}" y="${y+4}">${n}</text>`;
  const lo=Math.max(0,M.m-1.2816*M.sd),hi=Math.min(1,M.m+1.2816*M.sd);
  s+=`<g class="you"><line x1="${X(M.x)}" x2="${X(M.x)}" y1="${Y(lo)}" y2="${Y(hi)}"/><circle cx="${X(M.x)}" cy="${Y(M.m)}" r="6"/><text x="${X(M.x)+(M.x>.8?-10:10)}" y="${Y(M.m)+22}" text-anchor="${M.x>.8?"end":"start"}">You</text></g>`;
  for(const [t,g,x] of (S.dkg||[]).slice(-12))s+=`<rect class="guess" x="${X(x)-5}" y="${Y(g)-5}" width="10" height="10" transform="rotate(45 ${X(x)} ${Y(g)})"><title>Your guess on ${new Date(t).toLocaleDateString()}: ${pct(g)}</title></rect>`;
  s+=`<g class="hov" hidden><line y1="${T}" y2="${T+ph}"/></g><rect class="hit" x="${L}" y="${T}" width="${pw}" height="${ph}" data-l="${L}" data-w="${pw}"/></svg>`;
  const gs=S.dkg||[],lg=gs[gs.length-1],pOver=lg?Phi((lg[1]-M.m)/Math.max(M.sd,1e-3)):null,pp=p=>p>.99?">99%":p<.01?"<1%":pct(p);
  const tab=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1].map(x=>`<tr><td>${pct(x)}</td>${lines.map(l=>`<td>${pct(l[2](x))}</td>`).join("")}<td>${pct(dkPop(x))}</td></tr>`).join("");
  return `<div class="sec dk"><h2>The Dunning–Kruger curve, done honestly</h2>
  <p class="mute dkint">The famous "Mount Stupid" drawing isn't in the 1999 data. What Dunning and Kruger actually found is a flat line: people at the bottom rated themselves near the 62nd percentile while scoring at the 12th, and the best slightly underrated themselves. Much of that pattern is what probability does to a noisy guess, pulled toward a confident starting belief. Below, the dot and the solid line come from your own record: where you are, and where your current accuracy leads. The other two lines model how a typical learner would <em>feel</em> at each point on this path.</p>
  <div class="dkwrap">${s}<div class="dktip" hidden></div></div>
  <div class="dkleg"><span><i class="k s-act"></i>Measured, at your pace</span><span><i class="k s-fb"></i>Felt, with graded answers</span><span><i class="k s-nofb"></i>Felt, judging yourself</span><span><i class="k s-pop"></i>Internet version (not in the data)</span><span><i class="k you"></i>You, with 80% interval</span>${gs.length?`<span><i class="k gs"></i>Your guesses</span>`:""}</div>
  <div class="dkstats"><div><b>${pct(M.m)}</b><span>of all ${M.N.toLocaleString()} problems you'd likely solve now (80% interval ${pct(lo)} to ${pct(hi)})${M.att<20?". Mostly the starting assumption until you've attempted more":""}</span></div><div><b>${pct(dkFelt(M.x,a,false))}</b><span>what a typical learner at your point would believe, marking their own work</span></div>${lg?(M.att>=20?`<div><b>${pp(pOver)}</b><span>chance your last guess (${pct(lg[1])}) overestimates you</span></div>`:`<div><b>${pct(lg[1])}</b><span>your last guess. After 20 attempted problems, this becomes the chance that it overestimates you.</span></div>`):""}</div>
  <div class="dkguess"><label for="dkg">Before looking too hard: what share of Deep End's problems do you think you could solve today?</label><div class="row"><input id="dkg" type="range" min="0" max="100" step="1" value="${lg?Math.round(lg[1]*100):50}" data-dkg><output id="dkgo">${lg?Math.round(lg[1]*100):50}%</output><button class="btn sm" data-act="dkguess">Place my guess</button></div><p class="small mute">Optional, and only for you. Each guess appears as a diamond, so you can watch your own calibration over time.</p></div>
  <details class="dkhow"><summary>How this is computed</summary><div class="prose">
  <p><b>Measured skill.</b> Each module's skill is a Beta distribution. It starts at Beta(1, 3), a mean of 25%, roughly guessing. Every problem you finish adds its credit to successes and the rest to failures, and each retry counts as one more miss. Your skill is the average over every module, weighted by how many problems it holds, so untouched modules count at their prior. The interval comes from the posterior variance. ${M.own?`Your accuracy so far is ${pct(a)}.`:`Until you have 20 attempts, the typical path assumes 80% accuracy on attempted work.`}</p>
  <p><b>Felt skill.</b> This follows the rational model of Jansen, Rafferty and Griffiths (2021). A learner starts with a confident belief of ${pct(DKP.mu0)}, worth ${DKP.k} problems of evidence, which is near what participants claimed in the original studies. Each problem is a glimpse of true skill, but you misjudge your own answer with probability ε. A misjudged glimpse carries only (1 − 2ε)² of a real one. So felt skill = (${DKP.k} × ${DKP.mu0} + n·(1 − 2ε)²·s) / (${DKP.k} + n·(1 − 2ε)²). Judging yourself uses their best fit, ε = ${DKP.e0} − ${DKP.al}·s, where weaker performers misjudge more. Deep End grades most answers, so with graded answers ε = ${DKP.efb}, and belief snaps to reality within a few dozen problems.</p>
  <p><b>Caveat.</b> The felt lines describe a typical learner, not you. Only your guesses can show how you actually feel. Statisticians argue that regression to the mean plus the better-than-average effect explain most of the original result (Nuhfer and colleagues; Gignac and Zajenkowski 2020). That is why the model needs nothing more exotic than noise and a prior.</p>
  <p class="small">Sources: <a href="https://pubmed.ncbi.nlm.nih.gov/10626367/" target="_blank" rel="noopener">Kruger and Dunning (1999)</a>; <a href="https://cocosci.princeton.edu/papers/DK_NHB_Final.pdf" target="_blank" rel="noopener">Jansen, Rafferty and Griffiths (2021)</a>.</p></div>
  <div class="tw"><table class="dkt"><thead><tr><th>Attempted</th><th>Measured</th><th>Felt, graded</th><th>Felt, self-judged</th><th>Internet</th></tr></thead><tbody>${tab}</tbody></table></div></details></div>`}
function dkHover(ev){const svg=ev.target.closest(".dkc");if(!svg||!DKM)return;const wrap=svg.parentNode,tip=wrap.querySelector(".dktip"),hov=svg.querySelector(".hov"),hit=svg.querySelector(".hit");
  if(ev.type==="pointerleave"){tip.hidden=true;hov.setAttribute("hidden","");return}
  const r=svg.getBoundingClientRect(),vb=760/r.width,px=(ev.clientX-r.left)*vb,L=+hit.dataset.l,w=+hit.dataset.w,x=Math.min(1,Math.max(0,(px-L)/w)),a=DKM.acc;
  const ln=hov.firstChild;ln.setAttribute("x1",L+x*w);ln.setAttribute("x2",L+x*w);hov.removeAttribute("hidden");
  tip.innerHTML=`<b>${pct(x)} attempted</b><span><i class="k s-act"></i>Measured ${pct(dkS(x,a))}</span><span><i class="k s-fb"></i>Felt, graded ${pct(dkFelt(x,a,true))}</span><span><i class="k s-nofb"></i>Felt, self-judged ${pct(dkFelt(x,a,false))}</span>`;
  tip.hidden=false;tip.style.left=Math.min(r.width-190,Math.max(0,(L+x*w)/vb+12))+"px"}

/* ================= career atlas, lore, drift, re-entry, dive mode ================= */
const DX=window.DEX||{atlas:{paths:[],domains:[]},lore:[],drift:{history:[],papers:[],proofs:[]}};
const AP={};for(const p of DX.atlas.paths)AP[p.id]=p;
function pathReady(p){let u=0,d=0;for(const id of p.courses){const cs=CS[id];if(!cs)continue;u+=cs.units;d+=cs.done}return u?d/u:0}
const pathsFor=cid=>DX.atlas.paths.filter(p=>p.courses.includes(cid));
const cpill=id=>CB[id]?`<a class="pill ${CS[id].cleared?"ok":""}" href="#/c/${id}">${esc(CB[id].code+" "+CB[id].title)}</a>`:"";
function towards(c){const ps=pathsFor(c.id);if(!ps.length)return"";return `<div class="toward"><h3>Counts toward</h3><div class="pills">${ps.map(p=>`<a class="pill" href="#/atlas/${p.id}">${esc(p.n)}</a>`).join("")}</div></div>`}
const MET=["Freedom","Upside","Stability","Intensity"];
const hv=p=>`--h0:${p.hue[0]};--h1:${p.hue[1]}`;
const firstLine=t=>(t.match(/^.{24,}?[.!?](?=\s+[A-Z\u201c"]|$)/)||[t])[0];
let SKY=null;
function skyStars(){if(SKY)return SKY;let x=20251219,s="",tw="";const r=()=>(x=(x*1103515245+12345)%2147483648)/2147483648;
  for(let i=0;i<150;i++){const cx=(r()*1000).toFixed(1),cy=(r()*600).toFixed(1),rr=(r()<.9?.5+r()*.8:1.3+r()*.9).toFixed(2),o=(.25+r()*.6).toFixed(2);
    if(i%12===0)tw+=`<circle cx="${cx}" cy="${cy}" r="${(+rr+.4).toFixed(2)}" style="animation-delay:-${(r()*6).toFixed(1)}s"/>`;else s+=`<circle cx="${cx}" cy="${cy}" r="${rr}" opacity="${o}"/>`}
  return SKY=`<g class="sky">${s}</g><g class="sky tw">${tw}</g>`}
function atlasChart(sel){const A=DX.atlas,D={};A.domains.forEach(d=>D[d.id]=d);const core=D.core;
  let s=`<svg class="chart ${sel?"small":""}" viewBox="0 0 1000 600" role="group" aria-label="Night sky of career paths"><defs>`;
  for(const p of A.paths)s+=`<radialGradient id="neb-${p.id}"><stop offset="0" stop-color="${p.hue[0]}" stop-opacity=".55"/><stop offset=".45" stop-color="${p.hue[1]}" stop-opacity=".18"/><stop offset="1" stop-color="${p.hue[1]}" stop-opacity="0"/></radialGradient><radialGradient id="st-${p.id}"><stop offset="0" stop-color="#fff"/><stop offset=".35" stop-color="${p.hue[0]}"/><stop offset="1" stop-color="${p.hue[1]}"/></radialGradient>`;
  s+=`<radialGradient id="neb-core"><stop offset="0" stop-color="#fff" stop-opacity=".22"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient></defs>`;
  for(const p of A.paths)s+=`<circle class="neb ${sel&&sel!==p.id?"dim":""}" cx="${p.x}" cy="${p.y}" r="${sel===p.id?190:130}" fill="url(#neb-${p.id})"/>`;
  s+=`<circle cx="${core.x}" cy="${core.y}" r="120" fill="url(#neb-core)"/>`+skyStars();
  for(const r of [120,240,360])s+=`<circle cx="${core.x}" cy="${core.y}" r="${r}" class="ring"/>`;
  for(const p of A.paths){s+=`<g class="routes ${sel===p.id?"on":""} ${sel&&sel!==p.id?"dim":""}" style="${hv(p)}">`;for(const d of p.dom.concat(p.dom.includes("core")?[]:["core"])){const t=D[d];s+=`<line class="${p.id==="founder"&&d!=="company"&&d!=="core"?"dash":""}" x1="${p.x}" y1="${p.y}" x2="${t.x}" y2="${t.y}"/>`}s+=`</g>`}
  for(const d of A.domains){if(d.id==="core")continue;s+=`<g class="port"><circle cx="${d.x}" cy="${d.y}" r="30"/><text x="${d.x}" y="${d.y+5}" text-anchor="middle">${esc(d.n)}</text></g>`}
  s+=`<g class="port core"><circle cx="${core.x}" cy="${core.y}" r="40"/><text x="${core.x}" y="${core.y+7}" text-anchor="middle">AI</text></g>`;
  for(const p of A.paths){const f=pathReady(p),r=8+f*9,left=p.x<core.x;
    s+=`<a href="#/atlas/${p.id}" class="star ${sel===p.id?"on":""} ${sel&&sel!==p.id?"dim":""}" style="${hv(p)}" aria-label="${esc(p.n)}, ${pct(f)} of its route cleared"><circle class="halo" cx="${p.x}" cy="${p.y}" r="${r+14}"/><circle class="dot" cx="${p.x}" cy="${p.y}" r="${r}" fill="url(#st-${p.id})"/><text x="${p.x+(left?-r-12:r+12)}" y="${p.y+6}" text-anchor="${left?"end":"start"}">${esc(p.n)}</text></a>`}
  return s+`</svg>`}
const pips=(n,lbl)=>`<span class="pips" role="img" aria-label="${lbl}: ${n} of 5">${[1,2,3,4,5].map(k=>`<i class="${k<=n?"on":""}"></i>`).join("")}</span>`;
const meters=(p,cls)=>`<dl class="meters ${cls||""}">${p.meters.map((n,i)=>`<div><dt>${MET[i]}</dt><dd>${pips(n,MET[i])}</dd></div>`).join("")}</dl>`;
function atlasView(id){const A=DX.atlas,p=AP[id];
  if(!p){const sky=A.paths.map((q,i)=>`radial-gradient(40% 70% at ${8+i*12}% ${i%2?85:10}%,color-mix(in srgb,${q.hue[i%2]} 34%,transparent),transparent 70%)`).join(",");
    let h=`<section class="band aurora" style="--zc:var(--z5);background:${sky},var(--z5)"><div class="wrap"><div class="ph"><h1 class="dream">Where the deep takes you</h1><p class="sub">Eight lives this curriculum opens onto, each drawn from real roles, real pay and real weeks. Step into one and look around. The stars brighten as you clear the courses on their routes.</p><div class="row" style="margin-top:22px"><button class="btn go" data-act="future">Show me a future</button></div></div></div></section>`;
    h+=`<div class="wrap atlas">${atlasChart()}<h2 class="fhead">Postcards from your futures</h2><ul class="futures">${A.paths.map(q=>{const f=pathReady(q);return `<li style="${hv(q)}"><a href="#/atlas/${q.id}"><span class="fsky"><span class="fplace">${esc(q.place)}</span></span><span class="fbody"><h3>${esc(q.n)}</h3><q>${esc(firstLine(q.vision))}</q>${meters(q,"mini")}<span class="fprog"><span class="meter"><i style="width:${f*100}%"></i></span><span>${pct(f)} of its route cleared</span></span></span></a></li>`}).join("")}</ul>`;
    return h+`<p class="small mute fine">Pay figures are rough ranges from posted salaries and self-reported data, gathered in ${esc(A.updated)}. Each path lists its sources. The scenes and arcs are illustrations of how things go when they go well; markets move, so treat all of it as orientation, not promise.</p></div>`}
  const f=pathReady(p);
  let h=`<section class="band vista" style="--zc:var(--z5);${hv(p)}"><div class="wrap">${crumbs([["Career atlas","#/atlas"],[p.n]])}<div class="vgrid"><div><p class="vplace">${esc(p.place)}</p><h1 class="dream">${esc(p.n)}</h1><p class="vtag">${esc(p.tag)}</p>${meters(p)}</div><blockquote class="vision"><p>${esc(p.vision)}</p></blockquote></div></div></section>`;
  h+=`<div class="wrap atlas" style="${hv(p)}"><section class="arc"><h2>Your arc</h2><p class="mute small">Illustrative, if it goes well. Not a promise.</p><ol>${p.arc.map(([y,t,pay,life])=>`<li><span class="yr">${esc(y)}</span><h3>${esc(t)}</h3><p class="apay">${esc(pay)}</p><p>${esc(life)}</p></li>`).join("")}</ol></section>
  <ul class="perks" aria-label="What this life gives you">${p.perks.map(x=>`<li>${esc(x)}</li>`).join("")}</ul>`;
  h+=`<div class="dossier"><div class="dmain"><p class="pitch">${esc(p.pitch)}</p>
  <section><h2>The money</h2><table class="pay"><tbody>${p.pay.map(([a,b])=>`<tr><th scope="row">${esc(a)}</th><td>${esc(b)}</td></tr>`).join("")}</tbody></table><p>${esc(p.money)}</p>${p.src&&p.src.length?`<p class="small mute">Sources: ${p.src.map(([t,u])=>`<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`).join("; ")}. Gathered ${esc(A.updated)}; treat as rough ranges.</p>`:""}</section>
  <section><h2>A week in the life</h2><ol class="week">${p.week.map(([d,t])=>`<li><b>${esc(d)}</b><span>${esc(t)}</span></li>`).join("")}</ol></section>
  <section><h2>The life</h2><p>${esc(p.life)}</p></section>
  ${p.theses?`<section><h2>Startup theses</h2><p class="mute">Hard problems this curriculum equips you to attack. Each comes with the cheapest experiment that could kill it, which is the right first step for any idea.</p><div class="theses">${p.theses.map(t=>`<article class="thesis"><h3>${esc(t.n)}</h3><p>${esc(t.p)}</p><dl><dt>Why now</dt><dd>${esc(t.why)}</dd><dt>Your edge</dt><dd class="pills">${t.edge.map(cpill).join("")}</dd><dt>First test</dt><dd>${esc(t.test)}</dd><dt>Main risk</dt><dd>${esc(t.risk)}</dd></dl></article>`).join("")}</div></section>`:""}
  <section><h2>Build for your portfolio</h2><ul class="blist">${p.build.map(b=>`<li>${esc(b)}</li>`).join("")}</ul><p class="small mute">Ship these like capstones: a public repository, linked from your <a href="#/portfolio">Portfolio</a>.</p></section>
  <section><h2>Beyond Deep End</h2><p class="mute">What this path needs that the curriculum does not teach.</p><ul class="blist">${p.beyond.map(([t,u])=>`<li><a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a></li>`).join("")}</ul></section></div>
  <aside class="aside"><div>${atlasChart(p.id)}</div><div><h3>Your route</h3><div class="meter" style="margin:6px 0"><i style="width:${f*100}%"></i></div><p class="small mute" style="margin-top:0">${pct(f)} of the courses on this route cleared</p><div class="pills">${p.courses.map(cpill).join("")}</div></div>
  <div><h3>Other lives</h3><ul class="olives">${DX.atlas.paths.filter(q=>q!==p).map(q=>`<li style="${hv(q)}"><a href="#/atlas/${q.id}">${esc(q.n)}</a></li>`).join("")}</ul><button class="btn sm" data-act="future" style="margin-top:12px">Show me another future</button></div></aside></div>`;
  return h+`</div>`}
let driftPick=null;
function driftItems(){const D=DX.drift;return D.proofs.map((x,i)=>"p"+i).concat(D.papers.map((x,i)=>"o"+i),D.history.map((x,i)=>"h"+i))}
function driftView(){const D=DX.drift;
  let h=`<section class="band driftband" style="--zc:var(--z2)"><div class="wrap"><div class="ph"><h1>Drift</h1><p class="sub">Nothing here counts and nothing is tracked. Wander through beautiful proofs, strange papers and the history of the field, for as long or as little as you like.</p><div class="row" style="margin-top:18px"><button class="btn lum" data-act="drift">Take me somewhere</button></div></div></div></section><div class="wrap drift">`;
  h+=`<section><h2>Beautiful proofs</h2><div class="proofs">${D.proofs.map((x,i)=>`<article class="pcard ${driftPick==="p"+i?"pick":""}" id="d-p${i}"><h3>${esc(x.t)}</h3><p class="by">${esc(x.by)}</p><div class="prose">${md(x.s)}</div></article>`).join("")}</div></section>`;
  h+=`<section><h2>Odd and wonderful papers</h2><ul class="odd">${D.papers.map(([t,u,n],i)=>`<li class="${driftPick==="o"+i?"pick":""}" id="d-o${i}"><a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a><p>${esc(n)}</p></li>`).join("")}</ul></section>`;
  h+=`<section><h2>A short history of thinking machines</h2><ol class="tl">${D.history.map(([y,t,n],i)=>`<li class="${driftPick==="h"+i?"pick":""}" id="d-h${i}"><span class="yr">${esc(y)}</span><div><h3>${esc(t)}</h3><p>${esc(n)}</p></div></li>`).join("")}</ol></section>`;
  return h+`</div>`}
function lastActive(){const today=dkey();let best=null;for(const[k,v]of Object.entries(S.days))if(v>0&&k!==today&&(!best||k>best))best=k;return S.days[today]>0?null:best}
function gapDays(k){const[y,m,d]=k.split("-").map(Number);return dayNum()-dayNum(new Date(y,m-1,d,12).getTime())}
function warmIds(){return Object.entries(S.ex).filter(([id,r])=>EX[id]&&r.ts&&r.ok!=null&&EX[id].t!=="proof").sort((a,b)=>b[1].ts-a[1].ts).slice(0,5).map(([id])=>id)}
function rampPanel(){const k=lastActive();if(!k||S.rampOff===k)return"";const g=gapDays(k);if(g<5)return"";
  const last=Object.values(S.ex).filter(r=>r.ts).sort((a,b)=>b.ts-a.ts)[0],lid=last&&Object.keys(S.ex).find(id=>S.ex[id]===last),lm=lid&&EX[lid]&&EX[lid].home.m?MB[EX[lid].home.m]:null;
  const w=warmIds().length;
  return `<div class="ramp"><p class="lbl">Welcome back</p><h2>The water's just as you left it.</h2><p>Your last dive was ${plural(g,"day")} ago${lm?`, in <a href="#/m/${lm.id}/brief">${esc(lm.title)}</a>`:""}. ${w?`A ${w}-problem warm-up on what you last worked on brings it back. Nothing is scored.`:"Pick up wherever you like."}</p><div class="row">${w?`<a class="btn go" href="#/review/warm">Warm up</a>`:""}<button class="btn" data-act="rampoff" data-k="${k}">${w?"Skip, dive straight in":"Got it"}</button></div></div>`}
const dive=()=>!!S.settings.dive;
function setDive(on){S.settings.dive=on;save();document.body.classList.toggle("dive",on);toast(on?"Dive mode on. Press Esc or Surface to come back up.":"Dive mode off.")}


/* ---------- personalisation ---------- */
const LK=window.DELOOK||{themes:{deep:["Deep End","",{}]},fonts:{},apply(){}};
const look=()=>S.settings.look||(S.settings.look={});
function setLook(k,v){const L=look();if(v===""||v==null)delete L[k];else L[k]=v;if(k==="theme"){delete L.lum;delete L.lure}save();LK.apply(L)}
function lookPanel(){const L=look(),th=L.theme||"deep",cs=getComputedStyle(document.documentElement),cur=k=>cs.getPropertyValue(k).trim();
  const sel=(k,label,opts,def)=>`<label>${label}<select data-look="${k}">${opts.map(([v,t])=>`<option value="${v}" ${(L[k]||def)===v?"selected":""}>${t}</option>`).join("")}</select></label>`;
  return `<div class="lookset"><h2 style="font-size:24px">Make it yours</h2><p class="mute" style="max-width:62ch">Your cave, your colours. Everything here changes instantly, stays in this browser, and costs nothing in speed: themes only swap colours, and the font choices use fonts that are already loaded or built into your device.</p>
  <div class="looks" role="group" aria-label="Themes">${Object.entries(LK.themes).map(([id,[n,d,v]])=>{const g=k=>v[k]||({"--z1":"#1A6A80","--z3":"#0F2C4F","--z5":"#05091A","--lum":"#6FF3DE","--lure":"#FFB547"})[k];
    return `<button class="look" data-act="look" data-v="${id}" aria-pressed="${th===id}"><span class="sw"><i style="background:${g("--z1")}"></i><i style="background:${g("--z3")}"></i><i style="background:${g("--z5")}"></i><i style="background:${g("--lum")}"></i><i style="background:${g("--lure")}"></i></span><b>${esc(n)}</b><span>${esc(d)}</span></button>`}).join("")}</div>
  <div class="lkrow">
   <label>Glow colour<span class="clr"><input type="color" data-look="lum" value="${esc(L.lum||cur("--lum")||"#6FF3DE")}" aria-label="Glow colour"><span class="small mute">links, ticks, highlights</span></span></label>
   <label>Lure colour<span class="clr"><input type="color" data-look="lure" value="${esc(L.lure||cur("--lure")||"#FFB547")}" aria-label="Lure colour"><span class="small mute">main buttons, your marker</span></span></label>
   ${sel("head","Interface and headings",[["grotesque","Bricolage Grotesque"],["serif","Source Serif"],["mono","JetBrains Mono"],["system","Your system font"],["georgia","Georgia"]],"grotesque")}
   ${sel("body","Reading text",[["serif","Source Serif"],["grotesque","Bricolage Grotesque"],["system","Your system font"],["georgia","Georgia"],["mono","JetBrains Mono"]],"serif")}
   ${sel("code","Code",[["mono","JetBrains Mono"],["sysmono","Your system monospace"]],"mono")}
   <label>Reading size: <span id="lksz">${L.size||19}px</span><input type="range" min="16" max="24" step="1" data-look="size" value="${L.size||19}"></label>
   ${sel("width","Line length",[["normal","Comfortable"],["wide","Wide"]],"normal")}
   ${sel("motion","Motion",[["full","Full"],["calm","Calm: no animation"]],"full")}
  </div>
  <div class="lkprev"><h3>Preview: the edge of stability</h3><div class="prose"><p>Gradient descent diverges on a quadratic once <span style="white-space:nowrap">${KX("\\eta > 2/\\lambda_{\\max}")},</span> yet networks train happily at the edge. <a href="#/atlas">A link</a>, <code>a_code(span)</code> and a button:</p></div><button class="btn go sm" type="button">Start the descent</button> <button class="btn lum sm" type="button">Take me somewhere</button></div>
  <button class="btn sm" data-act="lookreset">Reset to the original look</button></div>`}

/* ================= render + router ================= */
function render(keep){
  recompute();
  const h=location.hash.replace(/^#\/?/,"");route=h.split("/").filter(Boolean);
  const y=scrollY;let v="";
  const [r0,r1,r2]=route;
  if(!r0)v=mapView();
  else if(r0==="c"&&CB[r1])v=courseView(CB[r1]);
  else if(r0==="m"&&MB[r1])v=moduleView(MB[r1],r2||"brief");
  else if(r0==="x"&&CB[r1]&&CB[r1].exam)v=examView(CB[r1]);
  else if(r0==="p"&&CB[r1]&&CB[r1].project)v=projectView(CB[r1]);
  else if(r0==="review")v=reviewView();
  else if(r0==="library")v=libraryView();
  else if(r0==="log")v=logView();
  else if(r0==="portfolio")v=portfolioView();
  else if(r0==="atlas")v=atlasView(r1);
  else if(r0==="drift")v=driftView();
  else if(r0==="settings")v=settingsView();
  else v=mapView();
  app.innerHTML=v;setNav();
  document.body.classList.toggle("ai",!!sample);
  if(!r0)placeRuler();
  if(keep)scrollTo(0,y);
  const ta=$("#code");if(ta)ta.addEventListener("keydown",edKey);
  const imp=$("#imp");if(imp)imp.addEventListener("change",importFile);
  const lq=$("#libq");if(lq){lq.addEventListener("input",()=>{libQ=lq.value;const p=lq.selectionStart;render(true);const n=$("#libq");n.focus();n.setSelectionRange(p,p)})}
}
let lastHash="";
addEventListener("hashchange",()=>{if(!location.hash.startsWith("#/review"))rvQueue=null;const same=lastHash.split("/").slice(0,3).join("/")===location.hash.split("/").slice(0,3).join("/");lastHash=location.hash;render();if(!same)scrollTo(0,0);tctx()});
addEventListener("resize",()=>{if(!route[0])placeRuler()});

/* ================= events ================= */
document.addEventListener("click",ev=>{
  const b=ev.target.closest("[data-act]");if(!b)return;const a=b.dataset.act,id=b.dataset.id,mode=b.dataset.mode;
  if(b.tagName==="INPUT"&&b.type==="checkbox")return; // handled in change
  if(a==="pick"){const e=EX[id],o=+b.dataset.o;grade(id,mode,o===e.a,{ans:o})}
  else if(a==="tog"){const r=mode==="review"?RV[id]:(S.ex[id]||(S.ex[id]={}));const s=new Set(r.pick||[]);const o=+b.dataset.o;s.has(o)?s.delete(o):s.add(o);r.pick=[...s];if(mode!=="review")save();b.classList.toggle("sel");b.setAttribute("aria-pressed",s.has(o))}
  else if(a==="mcheck"){const e=EX[id],r=mode==="review"?RV[id]:(S.ex[id]||{});const p=(r.pick||[]).slice().sort();if(!p.length){toast("Select at least one option.");return}const ok=p.length===e.a.length&&[...e.a].sort().every((x,i)=>x===p[i]);grade(id,mode,ok,{ans:p})}
  else if(a==="reveal"){const r=mode==="review"?RV[id]:(S.ex[id]||(S.ex[id]={}));const ta=document.querySelector(`textarea[data-id="${id}"]`);r.draft=ta?ta.value:r.draft;r.shown=true;if(mode!=="review")save();render(true)}
  else if(a==="sgrade"){grade(id,mode,+b.dataset.v,{shown:true})}
  else if(a==="retake"){const [k,cid]=b.dataset.key.split(":");const list=k==="m"?MB[cid].ex:CB[cid].exam.problems;for(const e of list){const r=S.ex[e.id];if(r){delete r.ok;delete r.ans;delete r.pick;delete r.raw;delete r.shown;delete r.perm}}save();render();toast("Answers cleared. Options are reshuffled.")}
  else if(a==="brief"){ms(id).brief=Date.now();bump();render(true);toast("Briefing marked as worked through.")}
  else if(a==="unbrief"){delete ms(id).brief;save();render(true)}
  else if(a==="runlab")runLab(id,true);
  else if(a==="runonly")runLab(id,false);
  else if(a==="labreset"){if(confirmInline(b,"Discard your code?")){delete S.code[id];save();render(true)}}
  else if(a==="labsol"){const s=$("#sol");s.innerHTML=`<h3 style="margin:24px 0 10px">Reference solution</h3><div class="prose"><pre><code>${hl(MB[id].lab.solution,"py")}</code></pre></div>`}
  else if(a==="rvnext"){delete RV[id].cur;render();scrollTo(0,0)}
  else if(a==="libf"){libF=b.dataset.f;render(true)}
  else if(a==="pdone"){const p=S.proj[id]||(S.proj[id]={rubric:{}});if(!GH(p.link)){toast("Link the public GitHub repository first.");return}p.done=Date.now();bump();render(true);toast("Capstone complete.")}
  else if(a==="pundo"){const p=S.proj[id];if(p)delete p.done;save();render(true)}
  else if(a==="export")exportFile();
  else if(a==="pcopy")copyText(b.dataset.v,"Repository name");
  else if(a==="preadme")dl("README.md",capReadme(CB[id]),"text/markdown");
  else if(a==="preadmecopy")copyText(capReadme(CB[id]),"README");
  else if(a==="labdl")dl(labMod(MB[id])+".py",labFile(MB[id]),"text/x-python");
  else if(a==="labtdl")dl("test_"+id+".py",labTest(MB[id]),"text/x-python");
  else if(a==="labszip"){dl(LABS_REPO+".zip",labsZip());toast("Labs repository downloaded.")}
  else if(a==="pfcopy")copyText(profileMd(),"Profile summary");
  else if(a==="pfdl")dl("deep-end-portfolio.md",profileMd(),"text/markdown");
  else if(a==="wipe"){if(confirmInline(b,"Erase everything?")){S=blank();try{localStorage.removeItem(KEY)}catch(e){}render();toast("All progress erased.")}}
  else if(a==="gsave")gConnect();
  else if(a==="gistsave"){const v=($("#gtok").value||"").trim();if(!v){toast("Paste a token first.");return}const ch=v!==GS.token;GS.token=v;if(ch)GS.err="";saveGS();gistRun(true)}
  else if(a==="gistnow")gistRun(true);
  else if(a==="gistdel"){GS.token="";GS.err="";GS.pending=false;saveGS();clearTimeout(gT);render(true);toast("Token removed. The Gist itself stays on GitHub.")}
  else if(a==="gdel"){G={key:"",model:"",models:[]};saveG();enableAI();render(true)}
  else if(a==="tutor")openTutor();
  else if(a==="tclose")closeTutor();
  else if(a==="tchip")tSend(TCH[+b.dataset.i][1]);
  else if(a==="critique"){const e=EX[id];const ta=document.querySelector(`textarea[data-id="${id}"]`);const att=ta?ta.value.trim():"";if(!att){toast("Write an attempt first.");return}openTutor();tSend(`Critique my attempt at this problem rigorously. Point out every gap or error, but do NOT give me the full solution.\n\nProblem:\n${e.q}\n\nMy attempt:\n${att}\n\n(For your reference only, the model solution is:\n${e.sol})`)}
  else if(a==="toastx")$("#toast").hidden=true;
  else if(a==="look"){setLook("theme",b.dataset.v==="deep"?"":b.dataset.v);render(true)}
  else if(a==="lookreset"){S.settings.look={};save();LK.apply({});render(true);toast("Back to the original look.")}
  else if(a==="reload")location.reload();
  else if(a==="rampoff"){S.rampOff=b.dataset.k;save();render(true)}
  else if(a==="dkguess"){const v=+document.getElementById("dkg").value/100;(S.dkg||(S.dkg=[])).push([Date.now(),v,DKM.x,DKM.m]);if(S.dkg.length>60)S.dkg.shift();save();render(true)}
  else if(a==="future"){const ps=DX.atlas.paths,cur=route[1];let q;do{q=ps[Math.floor(Math.random()*ps.length)]}while(ps.length>1&&q.id===cur);location.hash="#/atlas/"+q.id}
  else if(a==="drift"){const all=driftItems();let n;do{n=all[Math.floor(Math.random()*all.length)]}while(all.length>1&&n===driftPick);driftPick=n;render(true);const el=document.getElementById("d-"+n);if(el)el.scrollIntoView({block:"center"})}
  else if(a==="dive")setDive(!dive());
});
document.addEventListener("change",ev=>{
  const lk=ev.target.dataset&&ev.target.dataset.look;if(lk&&ev.target.tagName==="SELECT"){const v=ev.target.value;setLook(lk,["grotesque","serif","mono","normal","full"].includes(v)&&v===({head:"grotesque",body:"serif",code:"mono",width:"normal",motion:"full"})[lk]?"":v);return}
  const b=ev.target.closest("[data-act]");if(!b)return;const a=b.dataset.act,id=b.dataset.id;
  if(a==="read"){const s=ms(id);s.read=s.read||{};s.read[+b.dataset.i]=b.checked;if(b.checked)bump();else save();render(true)}
  else if(a==="rub"){const p=S.proj[id]||(S.proj[id]={rubric:{}});p.rubric=p.rubric||{};p.rubric[+b.dataset.i]=b.checked;save();render(true)}
  else if(a==="divemode"){setDive(b.checked)}
  else if(a==="strict"){S.settings.strict=b.checked;save();toast(b.checked?"Strict mode on.":"Strict mode off. Everything is open.")}
  else if(a==="gmodel"){G.model=b.value;saveG();enableAI()}
  else if(a==="plink"){const p=S.proj[id]||(S.proj[id]={rubric:{}});p.link=b.value.trim();save();render(true)}
  else if(a==="ghuser"){pf().user=b.value.trim();save();render(true)}
  else if(a==="ghlabs"){pf().labs=b.value.trim();save();render(true)}
});
document.addEventListener("pointermove",ev=>{const h=ev.target.closest&&ev.target.closest(".dkc .hit");if(h)dkHover(ev);else{const t=document.querySelector(".dktip:not([hidden])");if(t)dkHover({type:"pointerleave",target:t.parentNode.querySelector(".hit")})}},{passive:true});
document.addEventListener("input",ev=>{
  const t=ev.target;
  if(t.dataset&&t.dataset.dkg!=null){const o=$("#dkgo");if(o)o.textContent=t.value+"%";return}
  if(t.dataset&&t.dataset.look){const k=t.dataset.look;if(k==="size"){setLook(k,+t.value===19?"":+t.value);const z=$("#lksz");if(z)z.textContent=t.value+"px"}else if(t.type==="color")setLook(k,t.value);return}
  if(t.id==="code"){S.code[t.dataset.id]=t.value;save()}
  else if(t.dataset&&t.dataset.act==="draft"){const id=t.dataset.id;const rv=route[0]==="review";const r=rv?(RV[id]||(RV[id]={})):(S.ex[id]||(S.ex[id]={}));r.draft=t.value;if(!rv)save()}
});
document.addEventListener("submit",ev=>{
  const f=ev.target.closest("[data-act=ncheck]");if(!f)return;ev.preventDefault();
  const id=f.dataset.id,mode=f.dataset.mode,e=EX[id],raw=f.querySelector("input").value,v=evalNum(raw);
  if(!isFinite(v)){toast("Enter a number or a simple expression like 3/8 or sqrt(2).");return}
  grade(id,mode,numOk(e,v),{raw});
});
function confirmInline(b,q){if(b.dataset.armed){return true}b.dataset.armed=1;const t=b.textContent;b.textContent=q+" Click again";setTimeout(()=>{if(b.isConnected){b.textContent=t;delete b.dataset.armed}},3500);return false}
function edKey(e){const ta=e.target;
  if(e.key==="Tab"){e.preventDefault();const s=ta.selectionStart,en=ta.selectionEnd;
    if(e.shiftKey){const ls=ta.value.lastIndexOf("\n",s-1)+1;if(ta.value.slice(ls,ls+4)==="    "){ta.value=ta.value.slice(0,ls)+ta.value.slice(ls+4);ta.selectionStart=ta.selectionEnd=Math.max(ls,s-4)}}
    else{ta.value=ta.value.slice(0,s)+"    "+ta.value.slice(en);ta.selectionStart=ta.selectionEnd=s+4}
    S.code[ta.dataset.id]=ta.value;save()}
  else if(e.key==="Enter"&&(e.ctrlKey||e.metaKey)){e.preventDefault();runLab(ta.dataset.id,true)}
  else if(e.key==="Enter"){const s=ta.selectionStart;const ls=ta.value.lastIndexOf("\n",s-1)+1;const ind=(ta.value.slice(ls,s).match(/^\s*/)||[""])[0]+(/:\s*$/.test(ta.value.slice(ls,s))?"    ":"");if(ind){e.preventDefault();ta.setRangeText("\n"+ind,s,ta.selectionEnd,"end");S.code[ta.dataset.id]=ta.value;save()}}
}
function exportFile(){const blob=new Blob([JSON.stringify(S,null,1)],{type:"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="deep-end-backup-"+dkey()+".json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);toast("Backup downloaded.")}
function importFile(ev){const f=ev.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);if(!o||o.v!==2)throw 0;S=Object.assign(blank(),o);save();render();toast("Progress restored.")}).catch(()=>toast("That file isn't a Deep End backup."))}
let toastT=0;function toast(t){const e=$("#toast");$("#toastT").textContent=t;e.hidden=false;clearTimeout(toastT);toastT=setTimeout(()=>e.hidden=true,4200)}

/* ================= Python labs (Pyodide in a worker) ================= */
const PYO=window.DE_PYO||"https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
const WSRC=`importScripts("${PYO}pyodide.js");let py=null,boot=null;
self.onmessage=async e=>{const d=e.data;
 try{
  if(!py){if(!d.warm)postMessage({k:"status",s:boot?"Starting Python…":"Downloading Python (about 10 MB, first run only)…"});boot=boot||loadPyodide({indexURL:"${PYO}"});py=await boot}
  if(d.pkgs&&d.pkgs.length){if(!d.warm)postMessage({k:"status",s:"Loading "+d.pkgs.join(", ")+"…"});await py.loadPackage(d.pkgs)}
  if(d.warm)return;
  py.setStdout({batched:s=>postMessage({k:"out",s})});py.setStderr({batched:s=>postMessage({k:"err",s})});
  const ns=py.globals.get("dict")();ns.set("__src__",d.code);ns.set("__name__","__main__");
  postMessage({k:"status",s:"Running your code…",go:1});
  try{await py.runPythonAsync(d.code,{globals:ns})}catch(err){postMessage({k:"error",w:"code",s:String(err.message||err)});return}
  if(d.tests){postMessage({k:"status",s:"Running the tests…"});try{await py.runPythonAsync(d.tests,{globals:ns})}catch(err){postMessage({k:"error",w:"tests",s:String(err.message||err)});return}postMessage({k:"pass"})}
  else postMessage({k:"done"});
 }catch(err){if(!py)boot=null;if(!d.warm)postMessage({k:"error",w:"load",s:String(err.message||err)})}};`;
let W=null,wTimer=0,wBusy=false;
function worker(){if(!W){W=new Worker(URL.createObjectURL(new Blob([WSRC],{type:"text/javascript"})))}return W}
function tidyTrace(s){const L=s.trim().split("\n");const i=L.findIndex(l=>/File "<exec>"/.test(l));const keep=(i>=0?L.slice(i):L.slice(-6)).filter(l=>!/^\s*File "\/lib\/python/.test(l));return keep.join("\n").replace(/File "<exec>"/g,"Your code")}
function runLab(id,withTests){
  if(wBusy){toast("Still running. Wait for it to finish.");return}
  const m=MB[id],L=m.lab,out=$("#out"),ta=$("#code");if(!out||!ta)return;
  if(withTests&&modLocked(m)){toast("This lab is locked.");return}
  const code=ta.value;S.code[id]=code;
  if(withTests){const s=ms(id);s.runs=(s.runs||0)+1;save()}
  out.innerHTML="";const add=(t,c)=>{const sp=document.createElement("span");if(c)sp.className=c;sp.textContent=t+"\n";out.appendChild(sp);out.scrollTop=out.scrollHeight};
  let w;try{w=worker()}catch(e){add("Couldn't start Python in this browser.","e");return}
  wBusy=true;
  const finish=()=>{wBusy=false;clearTimeout(wTimer)};
  w.onmessage=ev=>{const d=ev.data;
    if(d.k==="status"){add(d.s,"dim");if(d.go){clearTimeout(wTimer);wTimer=setTimeout(()=>{W.terminate();W=null;wBusy=false;add("Stopped after 60 seconds. Look for an infinite loop or a very slow step.","e")},60000)}}
    else if(d.k==="out")add(d.s);
    else if(d.k==="err")add(d.s,"e");
    else if(d.k==="error"){finish();
      if(d.w==="load")add("Couldn't load Python. Labs need an internet connection the first time.\n"+d.s,"e");
      else if(d.w==="tests"){const msg=tidyTrace(d.s);const am=msg.match(/AssertionError:?\s*(.*)$/s);add("A test failed"+(am&&am[1]?": "+am[1].trim():".")+"\n","e");if(!am)add(msg,"e")}
      else add(tidyTrace(d.s),"e");
      if(withTests)render(true),reattachOut(out)}
    else if(d.k==="pass"){finish();const s=ms(id);const first=!s.lab;s.lab=Date.now();if(first)bump();save();add("Passed. All tests green.","p");render(true);reattachOut(out);if(first)toast("Lab passed.")}
    else if(d.k==="done"){finish();add("Finished.","dim")}
  };
  w.onerror=e=>{finish();add("Python crashed: "+(e.message||"unknown error"),"e");W=null};
  w.postMessage({code,tests:withTests?L.tests:"",pkgs:L.pkgs||[]});
}
let warmed=false;
function warmLab(m){if(warmed||!m||!m.lab)return;const c=navigator.connection;if(c&&(c.saveData||/2g/.test(c.effectiveType||"")))return;warmed=true;
  (window.requestIdleCallback||(f=>setTimeout(f,1200)))(()=>{try{worker().postMessage({warm:1,pkgs:m.lab.pkgs||[]})}catch(e){}})}
function reattachOut(old){const n=$("#out");if(n&&old&&n!==old){n.innerHTML=old.innerHTML;n.scrollTop=n.scrollHeight}}

/* ================= optional Gist sync ================= */
/* Writes a read-only progress summary to one secret Gist. Kept apart from S, so backups never carry the token. */
const GSK="deepend.gist",GAPI="https://api.github.com/gists",GFILE="deep-end-progress.json";
let GS={token:"",id:"",url:"",last:0,err:"",pending:false,hash:""};
try{GS=Object.assign(GS,JSON.parse(localStorage.getItem(GSK)||"{}"))}catch(e){}
function saveGS(){try{localStorage.setItem(GSK,JSON.stringify(GS))}catch(e){}}
const isoD=t=>t?new Date(t).toISOString():null;
function modLast(m){const s=S.mod[m.id]||{};let t=typeof s.lab==="number"?s.lab:0;for(const e of m.ex||[]){const r=S.ex[e.id];if(r&&r.ts>t)t=r.ts}return t}
function progressDoc(){recompute();
  const d=depth(),rk=rank(d),ri=RANKS.indexOf(rk),nr=RANKS[ri+1],ex=Object.values(S.ex).filter(r=>r.ok!=null),right=ex.filter(r=>r.ok===true||r.ok===1).length;
  const zi=Math.max(0,ZONES.findIndex(Z=>d<Z.b)),zs=ZONES.map((Z,z)=>({zone:Z.n,depthRange_m:[Z.a,Z.b],fraction:+zoneStat(z).f.toFixed(4)}));
  let maxZ=-1;zs.forEach((z,i)=>{if(z.fraction>0)maxZ=i});
  const courses=C.map(c=>{const cs=CS[c.id];return{id:c.id,code:c.code,title:c.title,zone:ZONES[c.zone-1].n,fraction:+cs.frac.toFixed(4),cleared:cs.cleared,finalExamBest:cs.ex.best||0,finalExamPassed:cs.ex.passed,capstoneDone:cs.pr.done,
    dives:c.modules.map(m=>{const st=cs.mods[m.idx],T=modTime(m),last=modLast(m),sc=(st.crit.find(x=>x.k==="probs")||{}).sc;return{id:m.id,title:m.title,cleared:st.cleared,started:st.started,fraction:+st.frac.toFixed(4),
      steps:Object.fromEntries(st.crit.map(x=>[x.k,x.ok])),problemSetScore:sc?+sc.p.toFixed(4):null,labPassedAt:isoD(typeof (S.mod[m.id]||{}).lab==="number"?S.mod[m.id].lab:0),lastActivityAt:isoD(last),estimatedMinutes:Math.round(T.t)}})}});
  const mastered=[];for(const c of courses)for(const v of c.dives)if(v.cleared)mastered.push({id:v.id,title:v.title,course:c.code,clearedAboutAt:v.lastActivityAt});
  const built=C.filter(c=>c.project&&S.proj[c.id]&&(S.proj[c.id].link||S.proj[c.id].done)).map(c=>{const p=S.proj[c.id];return{course:c.code,capstone:c.project.title,repo:GH(p.link)?p.link.trim():null,done:!!p.done,doneAt:typeof p.done==="number"?isoD(p.done):null}});
  const labs=passedLabs().map(m=>({id:m.id,lab:m.lab.title,course:MC[m.id].code,passedAt:isoD(typeof S.mod[m.id].lab==="number"?S.mod[m.id].lab:0)}));
  const nu=nextUp(),k=lastActive(),gap=k?gapDays(k):0,warm=warmIds().map(id=>{const h=EX[id].home,m=h.m?MB[h.m]:null;return{problem:id,dive:m?m.title:null,course:CB[h.c].code}});
  return{schema:"deep-end-progress/1",app:"Deep End",exportedAt:new Date().toISOString(),timeZone:Intl.DateTimeFormat().resolvedOptions().timeZone,
    glossary:{dive:"one module of a course",phase:"one of the five depth zones of the curriculum",depth_m:"metres of depth, which move only when real work is cleared"},
    summary:{depth_m:Math.round(d),rank:rk[1],nextRank:nr?{name:nr[1],at_m:nr[0]}:null,dayStreak:streak(),divesCleared:courses.reduce((a,c)=>a+c.dives.filter(v=>v.cleared).length,0),divesTotal:courses.reduce((a,c)=>a+c.dives.length,0),coursesCleared:courses.filter(c=>c.cleared).length,coursesTotal:C.length,problemsAttempted:ex.length,problemsSolved:right,accuracy:ex.length?+(right/ex.length).toFixed(4):null,labsPassed:labs.length,strictMode:strict()},
    phase:{current:ZONES[zi].n,currentIndex:zi+1,max:maxZ>=0?zs[maxZ].zone:null,maxIndex:maxZ+1,ofPhases:ZONES.length,zones:zs},
    next:nu?{course:nu.c.code,dive:nu.m?nu.m.title:nu.title,step:nu.what,link:location.origin+location.pathname+nu.href}:null,
    reEntry:{lastActiveDay:k||dkey(),daysAway:gap,warmUpShown:!!k&&gap>=5&&S.rampOff!==k,warmUpProblems:warm},
    mastered,built:{capstones:built,labs},
    dailyLog:Object.entries(S.days).filter(([,v])=>v>0).sort().map(([date,actions])=>({date,actions})),
    calibrationGuesses:(S.dkg||[]).map(([t,g,x,m])=>({at:isoD(t),guess:g,attemptedShare:+(+x).toFixed(4),measuredAtTheTime:+(+m).toFixed(4)})),
    courses,
    notTracked:{minutesPerDive:"Deep End does not time study. estimatedMinutes is the curriculum's estimate per dive, and dailyLog counts cleared actions (problems, labs, readings) per day, not minutes.",
      cliffhangers:"Deep End has no open-questions feature, so there are none to export.",
      masteredDates:"Clearing a dive is not timestamped; clearedAboutAt is the latest recorded problem or lab activity in that dive."}}}
function hashStr(s){let h=2166136261;for(let i=0;i<s.length;i++){h^=s.charCodeAt(i);h=Math.imul(h,16777619)}return(h>>>0).toString(36)+s.length}
let gBusy=null,gAgain=false,gT=0;
function gistSoon(){if(!GS.token)return;GS.pending=true;saveGS();clearTimeout(gT);gT=setTimeout(()=>gistSync(),90e3)}
async function gistSync(opt={}){
  if(!GS.token)return false;
  if(gBusy){gAgain=true;return gBusy}
  gBusy=(async()=>{try{
    const doc=progressDoc(),body=JSON.stringify(doc),h=hashStr(JSON.stringify(Object.assign({},doc,{exportedAt:0})));
    if(!opt.force&&GS.id&&h===GS.hash){GS.pending=false;saveGS();return true}
    const hd={"Authorization":"Bearer "+GS.token,"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28","Content-Type":"application/json"};
    const payload={description:"Deep End progress (written by the app)",files:{[GFILE]:{content:body}}};
    const send=(url,method,p)=>fetch(url,{method,headers:hd,body:JSON.stringify(p),keepalive:!!opt.keepalive&&body.length<60000});
    let r=GS.id?await send(GAPI+"/"+GS.id,"PATCH",payload):null;
    if(!r||r.status===404){r=await send(GAPI,"POST",Object.assign({public:false},payload))}
    if(!r.ok){GS.pending=true;GS.err=r.status===401?"GitHub rejected the token. Make a new one with the gist scope.":r.status===403||r.status===404?"The token can't write Gists. Make sure it has the gist scope.":"GitHub answered "+r.status+". It will try again later.";saveGS();return false}
    const j=await r.json().catch(()=>({}));if(j.id){GS.id=j.id;GS.url=j.html_url||("https://gist.github.com/"+j.id)}
    Object.assign(GS,{last:Date.now(),err:"",pending:false,hash:h});saveGS();return true
  }catch(e){GS.pending=true;GS.err=navigator.onLine===false?"Offline. It will sync when you're back online.":"Couldn't reach GitHub. It will try again later.";saveGS();return false}
  finally{gBusy=null;if(gAgain){gAgain=false;setTimeout(()=>gistSync(),2e3)}}})();
  return gBusy}
function gistPanel(){const ago=GS.last?new Date(GS.last).toLocaleString():"";
  return `<div style="border-top:1px solid var(--line);padding-top:16px;margin-top:24px"><h2 style="font-size:24px">Sync to a GitHub Gist</h2><p class="mute">Optional. Deep End can keep a summary of your progress in one secret Gist, so other tools can read it. It writes about 90 seconds after your progress changes and when you leave the page. Studying never waits on it, and it catches up when you're back online.</p>
  <p class="small" style="padding:10px 14px;border-left:3px solid var(--lure);background:color-mix(in srgb,var(--lure) 7%,transparent);border-radius:0 10px 10px 0">A secret Gist is unlisted, not private: anyone who has its link can read it. The token and your Gemini key are never written to it.</p>
  <ol class="mute"><li>Open <a href="https://github.com/settings/tokens/new?scopes=gist&description=Deep%20End%20sync" target="_blank" rel="noopener">GitHub's new token page</a>. Only <b>gist</b> is ticked; pick an expiry and generate it.</li><li>Paste it below. It stays in this browser and is sent only to GitHub.</li></ol>
  <label for="gtok">GitHub token (gist scope)</label><input id="gtok" type="password" autocomplete="off" spellcheck="false" placeholder="ghp_…" value="${esc(GS.token)}">
  <div class="row"><button class="btn go" data-act="gistsave">${GS.token?"Save token":"Save and sync"}</button>${GS.token?'<button class="btn" data-act="gistnow">Sync now</button><button class="btn" data-act="gistdel">Remove token</button>':""}</div>
  <p id="gistst" class="small" style="margin-top:10px">${GS.url?`Your Gist: <a href="${esc(GS.url)}" target="_blank" rel="noopener">${esc(GS.url)}</a><br>`:""}${ago?`<span class="mute">Last synced ${esc(ago)}.</span>`:GS.token?'<span class="mute">Not synced yet.</span>':""}${GS.err?`<br><span style="color:var(--miss)">${esc(GS.err)}</span>`:""}</p></div>`}
async function gistRun(force){const st=$("#gistst");if(st)st.textContent="Syncing…";const ok=await gistSync({force});if(route[0]==="settings")render(true);if(ok)toast("Synced to your Gist.")}
window.addEventListener("online",()=>{if(GS.token&&GS.pending)gistSync()});
document.addEventListener("visibilitychange",()=>{if(document.visibilityState==="hidden"&&GS.token&&GS.pending){clearTimeout(gT);gistSync({keepalive:true})}});
if(GS.token&&GS.pending)setTimeout(()=>gistSync(),8e3);

/* ================= optional Gemini tutor ================= */
const GK="deepend.gemini",GBASE="https://generativelanguage.googleapis.com/v1beta/";
let G={key:"",model:"",models:[]};
try{G=Object.assign(G,JSON.parse(localStorage.getItem(GK)||"{}"))}catch(e){}
let sample=null;
function saveG(){try{localStorage.setItem(GK,JSON.stringify(G))}catch(e){}}
function gErr(st){const e=new Error("Gemini error "+st);e.code=st===429?"rate":(st===400||st===401||st===403||st===404)?"key":"fail";return e}
const errMsg=e=>e&&e.code==="rate"?"Gemini's free tier is rate-limited. Wait a minute and try again.":e&&e.code==="key"?"Google rejected the key or model. Check Settings.":"The tutor couldn't respond. Check your connection.";
const toContents=a=>(typeof a==="string"?[{role:"user",content:a}]:a).map(m=>({role:m.role==="assistant"?"model":"user",parts:[{text:String(m.content)}]}));
const partsText=j=>((j&&j.candidates&&j.candidates[0]&&j.candidates[0].content&&j.candidates[0].content.parts)||[]).filter(p=>!p.thought).map(p=>p.text||"").join("");
async function gStream(input,o){o=o||{};
  const res=await fetch(GBASE+"models/"+encodeURIComponent(G.model)+":streamGenerateContent?alt=sse",{method:"POST",headers:{"Content-Type":"application/json","x-goog-api-key":G.key},body:JSON.stringify({contents:toContents(input)}),signal:o.signal});
  if(!res.ok)throw gErr(res.status);
  const rd=res.body.getReader(),dec=new TextDecoder();let buf="",text="";
  const eat=l=>{l=l.trim();if(!l.startsWith("data:"))return;const d=l.slice(5).trim();if(!d||d==="[DONE]")return;try{const t=partsText(JSON.parse(d));if(t){text+=t;o.onText&&o.onText(text)}}catch(e){}};
  for(;;){const r=await rd.read();if(r.done)break;buf+=dec.decode(r.value,{stream:true});let i;while((i=buf.indexOf("\n"))>=0){eat(buf.slice(0,i));buf=buf.slice(i+1)}}
  eat(buf);return text}
function enableAI(){sample=G.key&&G.model?gStream:null;document.body.classList.toggle("ai",!!sample)}
enableAI();
const ver=id=>{const m=id.match(/gemini-(\d+(?:\.\d+)?)/);return m?parseFloat(m[1]):0};
async function gConnect(){
  const inp=$("#gkey"),st=$("#gstat"),key=(inp&&inp.value||"").trim();if(!key){toast("Paste a key first.");return}
  st.textContent="Connecting…";
  try{const res=await fetch(GBASE+"models?pageSize=200",{headers:{"x-goog-api-key":key}});if(!res.ok)throw gErr(res.status);
    const ids=((await res.json()).models||[]).filter(m=>!m.supportedGenerationMethods||m.supportedGenerationMethods.includes("generateContent")).map(m=>String(m.name).replace(/^models\//,"")).filter(i=>/^gemini/i.test(i)&&!/(image|tts|audio|live|embed|robotics|computer|veo|imagen)/i.test(i)).sort((a,b)=>ver(b)-ver(a));
    if(!ids.length){st.textContent="That key works, but no text models are available to it.";return}
    G.key=key;G.models=ids;const stable=ids.filter(i=>/pro/i.test(i)&&!/(preview|exp)/i.test(i)).concat(ids.filter(i=>/flash/i.test(i)&&!/(lite|preview|exp)/i.test(i)));
    G.model=ids.includes(G.model)?G.model:(stable[0]||ids[0]);saveG();enableAI();st.textContent="Testing "+G.model+"…";
    await gStream("Reply with one word: ready");render(true);$("#gstat").textContent="Connected, model "+G.model;
  }catch(e){st.textContent=e.code==="key"?"Google rejected that key. Check you copied all of it.":errMsg(e)}
}
let chat=[],ctrl=null;
const TCH=[["Go deeper","Go deeper on the topic of this page. Show the mechanism underneath, with the mathematics."],["Socratic quiz","Ask me one hard question about this page. Wait for my answer before revealing anything."],["Find my gap","Ask me three short diagnostic questions to find which prerequisite I'm missing for this page."],["Connect it","How does this page's topic connect to modern large language models? Be specific and cite primary sources by title."]];
function ctxText(){const[r0,r1]=route;if(r0==="m"&&MB[r1]){const m=MB[r1];return`Module "${m.title}" of ${MC[r1].code} ${MC[r1].title}. Briefing:\n${m.brief.slice(0,4000)}`}if(r0==="c"&&CB[r1])return`Course ${CB[r1].code} ${CB[r1].title}: ${CB[r1].tagline}`;return"The Deep End AI curriculum overview."}
function tctx(){const e=$("#tctx");if(!e)return;const[r0,r1]=route;e.textContent=r0==="m"&&MB[r1]?MB[r1].title:r0==="c"&&CB[r1]?CB[r1].title:""}
const SYS=()=>`You are a demanding, precise tutor inside "Deep End", a university-level AI curriculum. The learner is serious and wants rigor: use correct mathematics (LaTeX between $ signs), cite primary sources by author and title, never pad, never flatter. Prefer Socratic questions to giving answers away when they are working on a problem. Say plainly when something is uncertain.\n\nCurrent page context:\n${ctxText()}`;
function openTutor(){$("#tutor").hidden=false;tctx();$("#tin").focus()}
function closeTutor(){$("#tutor").hidden=true}
async function tSend(text){
  text=String(text||"").trim();if(!text)return;const l=$("#tlog");
  l.insertAdjacentHTML("beforeend",`<div class="msg u">${esc(text.length>600?text.slice(0,600)+"…":text)}</div>`);chat.push({role:"user",content:text});
  if(!sample){l.insertAdjacentHTML("beforeend",`<p class="mute">Add a Gemini key in <a href="#/settings" data-act="tclose">Settings</a> to use the tutor.</p>`);return}
  if(ctrl)ctrl.abort();ctrl=new AbortController();
  const b=document.createElement("div");b.className="msg a prose";b.innerHTML='<p class="mute">Thinking…</p>';l.appendChild(b);l.scrollTop=l.scrollHeight;
  const msgs=chat.slice(-14).map(m=>({...m}));msgs[0]={role:"user",content:SYS()+"\n\n---\n\n"+msgs[0].content};
  try{const t=await gStream(msgs,{onText:t=>{b.innerHTML=md(t);l.scrollTop=l.scrollHeight},signal:ctrl.signal});chat.push({role:"assistant",content:t});b.innerHTML=md(t)}
  catch(e){if(e&&e.name==="AbortError")return;b.innerHTML=`<p class="mute">${esc(errMsg(e))}</p>`}
}
$("#tchips").innerHTML=TCH.map(([l],i)=>`<button class="btn sm" data-act="tchip" data-i="${i}">${l}</button>`).join("");
$("#tform").addEventListener("submit",e=>{e.preventDefault();const v=$("#tin").value;$("#tin").value="";tSend(v)});
$("#tin").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("#tform").requestSubmit()}});
document.addEventListener("keydown",e=>{if(e.key!=="Escape")return;if(!$("#tutor").hidden)closeTutor();else if(dive())setDive(false)});
document.body.classList.toggle("dive",dive());

/* boot */
lastHash=location.hash;
document.querySelectorAll(".nav a").forEach(a=>{const k=a.dataset.nav;const ic={map:I.map,review:I.rev,atlas:I.atlas,drift:I.drift,library:I.lib,log:I.log,portfolio:I.pf,settings:I.set}[k];if(ic)a.insertAdjacentHTML("afterbegin",ic)});
render();
if(!S.seen){S.seen=1;save()}
if("serviceWorker" in navigator&&location.protocol==="https:")navigator.serviceWorker.register("sw.js").catch(()=>{});
if("serviceWorker" in navigator)navigator.serviceWorker.addEventListener("message",e=>{if(e.data&&e.data.k==="updated"){const b=$("#toast button");toast("Deep End was updated.");b.textContent="Reload";b.dataset.act="reload";clearTimeout(toastT)}});
window.__DE={S:()=>S,CS:()=>CS,md,evalNum,depth,grade,CB};
})();
