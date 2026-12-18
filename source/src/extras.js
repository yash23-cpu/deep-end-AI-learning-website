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
{id:"quant",n:"Quant researcher",tag:"AI × quantitative finance",dom:["markets"],x:690,y:190,
 pitch:"Find tiny, repeatable edges in noisy markets and bet real money on them. Prediction is the whole job, and the feedback is brutally honest: the P&L.",
 pay:[["New graduate, top proprietary trading firms and hedge funds (posted base, New York)","$235k–$300k base, plus a discretionary bonus"],["Experienced researcher (posted base)","$165k–$325k base; bonuses tied to performance can multiply total pay"],["Senior portfolio managers at multi-strategy platforms","Uncapped: pay is a share of the profit their book makes"]],
 money:"Very high cash pay early, with a long right tail. Bonuses depend on your desk and the year, so income is volatile. Little equity; it is a salary-and-bonus world.",
 week:[["Mon","Read overnight results from your signals and check the risk report."],["Tue","Clean a new alternative dataset and test whether it carries any information at all."],["Wed","Research review: defend your backtest against colleagues looking for look-ahead bias."],["Thu","Implement the surviving idea in the production research stack."],["Fri","Paper trade it, read two papers, and kill an idea that did not hold up out of sample."]],
 life:"New York, Chicago and London, with smaller hubs in Toronto, Amsterdam, Hong Kong and Singapore. Around 50–60 hour weeks, intense but intellectual, secretive (you do not publish) and very meritocratic. Non-competes of months to years are common when you leave.",
 courses:["prob","stat","opt","alg","info","ml","dl","nlp","tf","rl","sys","research"],
 beyond:[["Shreve, Stochastic Calculus for Finance I and II","https://link.springer.com/book/10.1007/978-0-387-22527-2"],["López de Prado, Advances in Financial Machine Learning (2018)","https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086"],["Hull, Options, Futures, and Other Derivatives","https://www.pearson.com/en-us/subject-catalog/p/options-futures-and-other-derivatives/P200000005938"],["Zhou, A Practical Guide to Quantitative Finance Interviews","https://www.amazon.com/dp/1438236662"]],
 build:["A backtester with purged, embargoed cross-validation (López de Prado) and an honest report of how many strategies you tried","Earnings-call transcripts embedded with a language model: does the tone shift predict post-earnings drift out of sample?","A limit-order-book simulator with a reinforcement-learning execution agent, benchmarked against TWAP"],
 src:[["Quantt, US quant salary guide","https://www.quantt.co.uk/resources/us-quant-salary-guide"],["Hedgeweek on PM pay (May 2026)","https://hedgeweek.com/news/hedge-fund-senior-pm-pay-potential-dwarfs-long-only-compensation"]]},
{id:"invest",n:"AI investment manager",tag:"AI × investment management",dom:["markets"],x:735,y:330,
 pitch:"Run money over months and years, not milliseconds. Use machine learning to read more companies, more carefully, than any human team, and to build portfolios that survive regime changes.",
 pay:[["Junior to mid-level portfolio manager, long-only asset managers (UK data)","About £75k–£300k total"],["Senior portfolio manager, long-only","Up to about £600k ($800k) total"],["Experienced hedge-fund portfolio manager","£150k–£200k base with bonuses of 150–200% of base"]],
 money:"Strong and steadier than trading, with upside through bonuses and, at your own fund, a share of fees and performance (the famous \"2 and 20\"). Toronto's giant pension funds pay well with excellent hours.",
 week:[["Mon","Investment committee: argue for a position with evidence, not narrative."],["Tue","Have your LLM pipeline read every filing and call in your sector; read the five that matter yourself."],["Wed","Factor and risk attribution: what is the portfolio actually betting on?"],["Thu","Meet a company's management, or an expert in their industry."],["Fri","Write the investment memo and update the model."]],
 life:"New York, Boston, London and Toronto, where the Canadian pension giants such as CPP Investments and Ontario Teachers' are based. Roughly 45–55 hours a week, long horizons, and more reading than coding. Your judgement compounds over a career.",
 courses:["stat","prob","opt","ml","pgm","nlp","tf","agents","safety","research"],
 beyond:[["Gu, Kelly and Xiu, Empirical Asset Pricing via Machine Learning (2020)","https://doi.org/10.1093/rfs/hhaa009"],["Kelly, Malamud and Zhou, The Virtue of Complexity in Return Prediction (2024)","https://doi.org/10.1111/jofi.13298"],["Grinold and Kahn, Active Portfolio Management","https://www.mheducation.com/highered/product/active-portfolio-management-quantitative-approach-producing-superior-returns-selecting-superior-returns-controlling-risk-grinold-kahn/M9780070248823.html"],["Damodaran's free valuation courses","https://pages.stern.nyu.edu/~adamodar/"]],
 build:["Replicate Gu, Kelly and Xiu on public data: which machine-learning models beat linear factor models, and why?","An agent that turns 10-K filings into a structured risk table, evaluated against a hand-labelled sample with intervals","A portfolio-construction study comparing mean–variance, risk parity and hierarchical risk parity out of sample"],
 src:[["Hedgeweek on PM pay (May 2026)","https://hedgeweek.com/news/hedge-fund-senior-pm-pay-potential-dwarfs-long-only-compensation"]]},
{id:"crypto",n:"Crypto and DeFi quant",tag:"AI × crypto and DeFi",dom:["chain","markets"],x:730,y:445,
 pitch:"Markets that never close, where the exchange itself is open-source code and every transaction is public. Model automated market makers, hunt for exploits before attackers do, and build agents that trade on-chain.",
 pay:[["Mid-career DeFi quant researcher or trader (market makers, crypto funds)","About $180k–$325k+ total, scaling with profit share"],["Tier-one crypto and TradFi crypto desks (crowd-sourced bands)","About $270k–$425k total including bonus or tokens"],["Security researchers","$150k–$200k+ base at audit firms; bug bounties have paid up to $10 million"]],
 money:"Volatile: part of the pay often comes in tokens that can multiply or collapse. Bug bounties and independent research can pay extraordinarily, and many people combine a salary with their own on-chain strategies.",
 week:[["Mon","Post-mortem on a weekend exploit: reconstruct the attack transaction by transaction."],["Tue","Model a new automated market maker's curve and find where its prices can be pushed."],["Wed","Ship an anomaly detector over mempool and on-chain data."],["Thu","Governance call; read a protocol's audit report."],["Fri","Fine-tune your strategy's risk limits, because the market is open all weekend."]],
 life:"Remote-first and global, with hubs in New York, London, Singapore, Dubai, Lisbon and Zug. The 24/7 market makes for irregular hours. The culture is young, pseudonymous and fast, and regulatory risk is part of the job.",
 courses:["alg","prob","stat","info","opt","ml","pgm","rl","agents","safety"],
 beyond:[["Nakamoto, Bitcoin: A Peer-to-Peer Electronic Cash System (2008)","https://bitcoin.org/bitcoin.pdf"],["Buterin, Ethereum Whitepaper (2014)","https://ethereum.org/en/whitepaper/"],["Daian et al., Flash Boys 2.0: Frontrunning, Transaction Reordering, and Consensus Instability in Decentralized Exchanges (2019)","https://arxiv.org/abs/1904.05234"],["Angeris and Chitra, Improved Price Oracles: Constant Function Market Makers (2020)","https://arxiv.org/abs/2003.10001"],["Adams et al., Uniswap v3 Core (2021)","https://app.uniswap.org/whitepaper-v3.pdf"]],
 build:["A graph-learning detector for rug pulls trained on labelled historical tokens, evaluated strictly forward in time","A simulator of a constant-product AMM with arbitrageurs, measuring liquidity providers' loss versus rebalancing","A dashboard that measures MEV extracted per block from public data"],
 src:[["Cointelegraph, highest-paying crypto jobs","https://cointelegraph.com/news/highest-paying-jobs-in-crypto-2025"]]},
{id:"econ",n:"AI economist",tag:"AI × economics research",dom:["economy"],x:290,y:440,
 pitch:"Use machine learning to answer causal questions about prices, labour and policy, and study the biggest economic question of the century: what AI itself does to work, growth and inequality.",
 pay:[["Tech-company economist, US (Amazon median total)","About $288k; roughly $212k, $298k and $401k on average at levels L4, L5 and L6"],["Central banks and government research","Lower cash pay, with stability, pensions and policy influence"],["Academic economist","Varies widely by field and school; finance and economics faculty are among the best-paid academics"]],
 money:"Comfortable rather than spectacular, unless you move into tech or finance, where economists are paid like senior scientists. Most research roles require an economics PhD.",
 week:[["Mon","Design a pricing experiment with product and engineering."],["Tue","Estimate a causal effect with double machine learning and argue about the identifying assumptions."],["Wed","Read the new working papers on AI and labour markets."],["Thu","Present results to leadership: one number, its interval, and what to do."],["Fri","Write: a paper, a policy note or an internal memo."]],
 life:"Seattle, New York, the Bay Area, Washington, London, Ottawa and Toronto, plus universities anywhere. Around 40–50 hours a week with an academic rhythm. Prestige comes from ideas and publications rather than profit and loss.",
 courses:["prob","stat","opt","pgm","ml","rl","agents","safety","research"],
 beyond:[["Mullainathan and Spiess, Machine Learning: An Applied Econometric Approach (2017)","https://www.aeaweb.org/articles?id=10.1257/jep.31.2.87"],["Athey and Imbens, Machine Learning Methods That Economists Should Know About (2019)","https://arxiv.org/abs/1903.10075"],["Eloundou et al., GPTs are GPTs: An Early Look at the Labor Market Impact Potential of Large Language Models (2023)","https://arxiv.org/abs/2303.10130"],["Brynjolfsson, Li and Raymond, Generative AI at Work (2023)","https://arxiv.org/abs/2304.11771"],["Angrist and Pischke, Mostly Harmless Econometrics","https://press.princeton.edu/books/paperback/9780691120355/mostly-harmless-econometrics"]],
 build:["Estimate the effect of an LLM tool on worker productivity with a difference-in-differences design on public data","Simulate a market of LLM agents and test whether they collude on price, as Calvano et al. found for Q-learning","A nowcast of monthly inflation from public alternative data, evaluated against real-time consensus"],
 src:[["Levels.fyi, Amazon economist pay","https://www.levels.fyi/companies/amazon/salaries/economist"]]},
{id:"founder",n:"AI-native founder",tag:"AI × building a company",dom:["company","markets","chain","economy"],x:330,y:205,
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
{id:"mle",n:"Machine learning engineer",tag:"Core AI",dom:["core"],x:470,y:395,
 pitch:"Make models work in the real world: data pipelines, training at scale, serving, evaluation and the long tail of failures. The most common AI job, and the foundation for every other path.",
 pay:[["Toronto, all levels (salary guide)","About CAD $120k–$200k, median about $170k base"],["US big tech and AI startups","Usually considerably higher, with equity"]],
 money:"Reliable, high, and portable across industries, including finance and crypto, which hire ML engineers at a premium.",
 week:[["Mon","Debug a silent training regression."],["Tue","Design an evaluation set with the product team."],["Wed","Speed up inference by a factor of two."],["Thu","Code review and a design document."],["Fri","Ship, and write the post-mortem for what broke."]],
 life:"Everywhere, including remote. Typically 40–50 hours a week with good work–life balance outside crunch periods. The most portable skill set on this chart.",
 courses:["py","la","calc","prob","ml","dl","cv","nlp","tf","sys","agents"],
 beyond:[["Huyen, Designing Machine Learning Systems","https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/"],["Google, Rules of Machine Learning","https://developers.google.com/machine-learning/guides/rules-of-ml"]],
 build:["An end-to-end service: a model fine-tuned on your own data, served behind an API with monitoring and an evaluation dashboard"],
 src:[["Morgan McKinley, Toronto ML engineer salary guide","https://www.morganmckinley.com/ca/salary-guide/data/machine-learning-engineer/toronto"]]},
{id:"research",n:"Research scientist",tag:"Core AI",dom:["core"],x:590,y:250,
 pitch:"Push the frontier itself: new architectures, training methods, reasoning and science. The path DE 507 and DE 508 prepare you for.",
 pay:[["Frontier labs, entry-level technical staff (self-reported)","Roughly $250k–$370k total"],["Frontier labs, research scientists (self-reported medians)","Around $1M+ at OpenAI; Google DeepMind about $413k at L5 and $590k at L6"],["Academia","Far lower, with freedom and students"]],
 money:"At the top labs, among the best-paid jobs in the world, much of it in equity. A handful of star researchers command packages in the tens of millions.",
 week:[["Mon","Read the weekend's papers; most are noise, one matters."],["Tue","Run the ablation that decides whether the idea is real."],["Wed","Reading group; argue about a result."],["Thu","Debug a training instability at scale."],["Fri","Write up results for the team, with error bars."]],
 life:"San Francisco, London, New York, Toronto (Vector Institute, Cohere and the lab offices) and Montreal. Intense, collaborative and fast-moving, with huge compute budgets. A PhD or an exceptional public research record is usually expected.",
 courses:["la","calc","prob","opt","info","ml","dl","tf","gen","rl","post","theory","interp","research"],
 beyond:[["Schulman, An Opinionated Guide to ML Research","http://joschu.net/blog/opinionated-guide-ml-research.html"]],
 build:["Your DE 508 capstone, posted on arXiv or submitted to a workshop"],
 src:[["HeroHunt, what OpenAI and Anthropic pay (2026)","https://www.herohunt.ai/blog/what-openai-and-anthropic-pay-engineers-2026/"]]},
{id:"safety",n:"AI safety researcher",tag:"Core AI",dom:["core"],x:400,y:285,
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
