# State of AI 2026

OpenRouter · December 2026. Published December 2026. Data through 2026-11-30.

For agents: every figure's chart data is at https://openrouter.ai/state-of-ai-2026.json. Reading gui...

## Part I: Introduction

It's trite to say there are decades where nothing happens and weeks where decades happen.

But this past year was full of decades.

In the week of December 1, 2025, OpenRouter processed 5.4 trillion tokens, with Grok 4.1 Fast leading all models at 652 billion.

In the last full week of November 2026, 250 trillion tokens flowed through the platform. In fact, in...

This massive expansion in token usage came from a number of underlying factors, but the advent of tr...

Agents use langauge models in starkly different fashion from someone typing into a chat window. They...

At that scale, tiny differences in token prices add up fast. AI as an industry began to optimize aro...

Through January and February 2026, only a few model labs had models capable of performing well in th...

Agentic use of open-weight models rewrote our token leaderboard. Open-weight models handled 73% of t...

As agentic usage skyrocketed and open-weight labs became viable options, a question remained: would ...

We feel a responsibility to share what we see on OpenRouter as the still-nascent world of AI evolves...

In the report ahead, we'll cover the year in numbers, the rise of agents, which models customers cho...

To the numbers.

## Part II: The year in numbers

**25×** more tokens than the year before

### Fig. II.1: 25× the tokens, 9× the spend

Token usage exploded through two key mechanisms: customers sent more requests and those requests wer...

These yearly totals understate how fast usage is growing. In the week of November 9, OpenRouter proc...

About 1.8 new models went live on OpenRouter per day in 2026. Total inference providers expanded fro...

## Part III: Agentic takeoff

**79%** of tokens came from agentic API keys in Nov

### Fig. III.1: Agentic tokens passed human tokens in the week of February 2

Weekly tokens by API key activity type.

February 6 may hold a special place in the history of AI: the first day agents used more tokens than humans.

That agent-to-human token gap grew steadily in the sprinttttttg and then surged forward in the fall, reach...

### Fig. III.2: How the agentic classifier works

API keys by monthly agentic score, October.

We give every API key with classified traffic a score from 0 to 1 across a weighted 7-signal classif...

Once classified, these keys act in very different ways. In October, agentic keys averaged 112 turns ...

### Fig. III.3: Agents are becoming the dominant consumers of tokens, even though most generations come from non-agentic keys

Agentic share of traffic by tokens, spend, API keys, and generations.

In December 2025, agentic keys accounted for about a fifth of both tokens and spend. By November, th...

Pricing per token for human vs. agentic users went in the opposite direction. At blended effective r...

### Fig. III.4: Agentic generations are 24× longer than human ones

API key activity type by month.

Agentic requests started large and kept growing. In December, the average agentic request carried 11...

Agents typically send earlier instructions, files, and tool results back to the model at each step, ...

Human usage follows different patterns. In October, 25% of their requests asked for structrued outpu...

### Fig. III.5: Agentic keys now read over 90% of input tokens from cache

Cached share of prompt tokens by key type.

Agentic cache rates improved more than almost any other measure in this report.

That massive gap in cost has spurred the entire industry (both model makers and model providers) to ...

Put another way, the uncached share of agentic input plunged from 45% to 9%. That represents million...

### Fig. III.6: Not every lab went agentic at the same time

Weekly share of tokens sent by agentic API keys, Anthropic vs. DeepSeek.

It is often stated that closed-weight frontier models (like those from Anthropic or OpenAI) are "3-6...

The advent of quality agentic work is a great example of what that looks like in practice. In the be...

DeepSeek, by contrast, saw the share of its tokens classified as agentic linger in the single-digits...

### Fig. III.7: By November, most labs were majority agentic

Agentic share of each lab’s tokens, monthly.

Of course not all open-weight labs are the same. Anthropic and Moonshot AI both crossed over 50% age...

By November, Google was the only lab still below 50%. Yet this metric doesn't tell the full pictrue,...

### Fig. III.8: What each lab's tokens are used for

Share of each lab’s tokens by task.

Agents are increasingly dominant, but they don't touch all categories of work equally. Software use ...

The mix of work varies widely by lab. Software made up 72% of Moonshot AI's classified tokens but on...

There are also specific model makers like TypeSafe (creator of Jev) and Perplexity that specialize t...

## Part IV: The model race

**84%** of tokens in Nov went to models less than 3 months old (Fig. IV.10)

### Fig. IV.1: Open-weight share of tokens and spend

Excludes stealth models.

In last year's report, we wrote that open-weight models had reached an equilibrium at roughly 30% of tokens. That didn't last.

In February, Kimi K2.5 and MiniMax M2.5 climbed to the top of our token leaderboard and pushed open-...

While tokens shifted decisively to open-weight, spend stubbornly refused to follow. Open-weight mode...

To be clear, closed-weight models aren't shrinking. Spending on closed-weight models still grew near...

### Fig. IV.2: DeepSeek leads open-weight tokens and spend, with Z.ai close behind on spend

Share of open-weight totals by model lab, stealth tokens excluded.

It is a misconception that all open-weight models are low cost. Just as in the closed-weight ecosyst...

DeepSeek led on both volume (46% of open-weight tokens) and spend (31%), with Z.ai nearly matching i...

Seven of the top ten open-weight labs by tokens are based in China. Together they accounted for 83% ...

### Fig. IV.3: Top 13 open-weight model families

Share of open-weight tokens by month.

In January 2025, Meta's Llama family accounted for a third of all open-weight tokens. By November 20...

DeepSeek, by contrast, has proven to be the open-weight leader. Its open-weight share plunged from 3...

Other open-weight surges proved much less durable. Xiaomi's MiMo family fell from 15% of open-weight...

### Fig. IV.4: The closed-model frontier race

Share of closed-model spend by lab. Monthly: models at 2% or more of closed spend in any month. Last...

On the closed-weight side of the market, the dominance of Anthropic early in 2026 has given way to a...

Back in June, Anthropic held 68% of spend across the four closed-weight frontier labs (Anthropic, Op...

Anthropic answered three weeks later with Claude Opus 5.5, priced at $4 per million input tokens and...

Google, which had languished for much of the year, found a spark in the last 30 days. A series of qu...

The last-12-weeks view shows how quickly Google's spark caught. Google held 19% of the four labs' sp...

### Fig. IV.5: Open-weight models win on volume, closed models win on spend

Top model for each task by share of tokens or spend. Click a group bar to see tasks.

That split between open-weight volume and closed-weight spend holds across nearly every category of ...

There are exceptions. Within software, in the security assessment, which involves evaluating your ow...

Perhaps the most surprising finding: in interactive roleplay, Claude Sonnet 4.5 still led spend at 1...

### Fig. IV.6: The top coding model, week by week

The #1 model's weekly share of programming tokens (or spend), weeks of Dec 1, 2025–Nov 23. Requests ...

No model held the top spot in coding tokens for long. Fourteen different models led coding tokens fo...

Claude led coding spend in 44 of 52 weeks, but the leader's share shrank. Opus 4.5 took 74% of codin...

Claude models benefitted from a scattered landscape at the start of the year when many key competito...

### Fig. IV.7: DeepSeek went from 3% to 36% of coding tokens, but Anthropic still takes the most coding spend

Share of programming tokens (or spend) by lab, 4-week rolling average. Ten largest labs.

Across all closed-weight spend, Anthropic held off OpenAI—but cracks in the coding market specifical...

Coding tokens changed hands far more often: of the ten largest labs, seven led the group at some poi...

Open-weight labs are taking a serious share of coding spend, too. In the week of November 9, Moonsho...

### Fig. IV.8: The smartest models are not always the most used

November share of OpenRouter tokens or spend. Dot size shows the other measure.

2026 also saw an explosion of benchmarks, quantifying the performance of different models, harnesses...

However, benchmark leaderboards and real-world traffic tell very different stories. Of the ten highe...

Token volume is an imprecise measure of utility, but even as a proxy the gap between benchmark ranki...

### Fig. IV.9: Model half-lives have gotten shorter

Weekly share of OpenRouter tokens for the 25 most-used models in 2026.

No model spends a full year at the top. Some barely get two weeks. GPT-5.6 Luna peaked at 18% of all...

Open-weight models do have one durability advantage: they can outlive their makers' deprecation sche...

### Fig. IV.10: Tokens flow quickly to new models

Monthly share of tokens by model age.

Most traffic on OpenRouter now runs on models that didn't exist a quarter ago. By October, 82% of al...

This combined with the increased pace of model launches means that each model has a narrower window ...

### Fig. IV.11: Lab retention varies widely over time

Accounts using a lab N months after their first month, relative to month 1 (month 1 = 100%), cohorts...

Among accounts that first tried a lab between December 2025 and April 2026, no lab had more than 41%...

The reference timeframe can also change conclusions. Z.ai had 65% as many active accounts in month 2...

DeepSeek's later cohorts held on even better. Accounts that joined in May and June (after V4 Flash l...

### Fig. IV.12: Launch cohorts have higher retention than users who come later

Share each weekly cohort still using the model N weeks after its first week.

Last year, we described the Cinderella "glass slipper" effect: when a new model fits a workload well...

So when are these early adopters convinced to switch models? It's most common when a successor model...

It is easy to frame these model swapping decisions as a reflection of "loyalty" to one lab or anothe...

## Part V: Price per million tokens

**−84%** blended price per 1M paid tokens, Jan to Nov 2026

### Fig. V.1: Blended price per 1M tokens fell 84%

Weekly spend per 1M paid tokens, Jan–Nov.

In the first full week of January 2026, a million paid tokens on OpenRouter cost users an average of...

Blended prices hovered between $0.60 and $0.80 through the sprinttttttg, then broke sharply downward in mi...

### Fig. V.2: Why has price per token fallen?

Decline in blended price per 1M tokens split into component parts. Shapley decomposition: each drive...

There is a seemingly easy story to tell here, one in which labs slashed their list prices in a race ...

Across all AI usage, though, these cheaper successors did little to move prices. Instead, three stru...

Newer models launching at lower prices shaved just 3 points off the total. In this view, "newer mode...

Launch prices for new models did often fall, but not uniformly. Moreover, the mix of traffic between...

### Fig. V.3: Inference providers improved agentic cache rates dramatically

Each bubble is an inference provider, open-weight models only. Agentic cache rate is the cached shar...

Agentic cache turned out to be a bigger cost lever than any cut to list prices. Across the open-weig...

By November, the field had expanded fivefold to 75 providers, and the median agentic cache rate had ...

Had agentic cache rate remained flat over the year, OpenRouter customers would have been hit with hu...

### Fig. V.4: Open-weight tokens grew faster and prices declined further

Change in weekly paid tokens, total spend, and price per token, indexed to the week of Jan 5.

The second driver of token price decline was a classic mix shift. Between early January and late Nov...

Both sides of the market got much cheaper on their own: blended price per token fell 79% for open-we...

### Fig. V.5: Agentic keys now send 94 input tokens per output token

Paid input tokens divided by output tokens, split by key type.

The third big driver comes from the shape of agentic traffic. Because output tokens cost several tim...

Across all paid traffic, the ratio of input to output tokens roughly quadrupled, from 11.5 in early ...

### Fig. V.6: 7 of 11 successor models launch at lower list prices

List price per 1M tokens of each family’s most-used January model and its November successor, priced...

Finally we arrive at list prices themselves. Model labs rarely discount an existing model. They pref...

The steepest cuts landed in the smaller, high-volume tiers: Haiku 5.5 led the way at 85% below Haiku...

Prices can and do increase as well, as labs push upmarket with more capable releases. Moonshot AI's ...

### Fig. V.7: Each lab saw prices fall for different reasons

Blended price per 1M paid tokens by lab. The model category combines list price cuts, the open vs. closed mix, and newer models.

Every major lab saw price per 1M tokens fall in 2026, yet no two labs got there the same way.

DeepSeek saw the sharpest drop of all, dropping 90% from $0.34 to $0.03 per million tokens, driven b...

Anthropic fell 70% ($2.72 to $0.82) and is a great example of the interplay between price cuts and t...

Moonshot AI moved upmarket with Kimi K3 and K3.1 Pro added 62 percentage points to its price change,...

Google fell the least, down 27% ($0.72 to $0.52), held back by pricier newer models (+9 points) and ...

### Fig. V.8: Agentic traffic saw larger price declines than human traffic

Blended price per 1M paid tokens split by API key type.

Splitting the price drop by key type shows how agentic traffic flipped from the most expensive workl...

In the first week of January, agentic keys paid $1.00 per million tokens, more than human keys at $0...

### Fig. V.9: Media creation remains costly per 1M tokens

Share of classified tokens vs. average price per 1M tokens. Bubble size shows the number of requests.

Across 39 tasks in our taxonomy, effective token prices span more than two orders of magnitude, from...

Most high-volume text work clusters in a tight band between $0.07 and $0.28 per million tokens. Soft...

Media workloads sit in an entirely different price regime: image generation averaged $3.15 per milli...

Among pure text workloads, math and logic is the lone outlier at $1.01 per million tokens, more than...

### Fig. V.10: The cheapest model in a lab’s family is not always the most used

Models with paid traffic for the ten largest labs, Oct 5–Nov 1. Each row is a lab, ordered from high...

These are the ten largest labs on OpenRouter by tokens. Average prices (on a token-weighted basis) s...

At six of the ten labs, traffic pools at the very bottom of the price ladder. MiniMax M3.1 Flash ($0...

But some labs see much less correlation between price and token volume. At Anthropic, the flagship C...

Most shockingly, Moonshot AI's Kimi K3 ($0.66) drove 70% of its tokens. An open-weight lab averaged ...

### Fig. V.11: Tokens up 52× in 2026, spend up 8.4×

Weekly paid tokens, spend, and average price per token, indexed to the week of Jan 5 (1×), through t...

For the first nine months of 2026, AI resembled a textbook case of the Jevons paradox. As blended to...

There's been a bit of a wobble since. Weekly paid spend reached 8.2× January in the week of October ...

There's a distinct possibility that developers and businesses simply got more disciplined about AI b...

Jevons paradox holds that added aggregate consumption can more than offset initial savings—but it do...

## Part VI: Inference marketplace

**65 → 108** inference providers serving traffic, Dec 2025 vs. Nov 2026

### Fig. VI.1: Open-weight traffic is served by ever more providers

Providers serving each open-weight model with traffic, monthly. The purple dashed line is the 90th p...

Once a lab publishes its weights, anyone with GPUs can compete to serve them. In November, 50 differ...

Between December 2025 and November 2026, the number of inference providers serving traffic on OpenRo...

Inference clouds are following the same power law as developers in many ways. Rather than hosting an...

This is a double-edged sword, of course. While it's impressive to watch cost fall and quality rise i...

### Fig. VI.2: DeepSeek V4.1 Flash 1017 has 50 providers and a 17× price range

Effective price per 1M tokens by provider serving DeepSeek V4.1 Flash. One bubble per provider; size = total tokens.

One model, 50 providers all serving the exact same weights. It'd be reasonable to assume that prices...

Open-weight inference is not a simple race to the lowest sticker price. Speed, uptime, cache hit rat...

### Fig. VI.3: The models with high traffic have the most provider attention

Open-weight models by cost and provider count; bubble size = total tokens.

Perhaps unsurprisingly, models with strong token traffic are the most attractive for inference providers to serve.

Yes, the most crowded models are often remarkably cheap: DeepSeek V4.1 Flash (41 providers at $0.04)...

But low prices aren't what draw the crowd. GLM 5.3 had the most providers on the platform (43) and s...

Price still matters at launch: a new model (and its providers) needs a competitive price per token t...

### Fig. VI.4: No single provider has a permanent lead

Rank among the top providers by share of open-weight tokens served monthly on OpenRouter.

Topping the open-weight provider leaderboard on any given day is tough. Over a full year, the leaderboard sees a lot of variety.

Among the seven largest open-weight inference providers in recent months, six held the number 1 spot...

Every time a new flagship model launches, this ranking resets around whichever providers can spin up...

### Fig. VI.5: The live marketplace incentivizes faster, higher quality tokens

Each dot is one provider endpoint, daily, Oct 11–Nov 30. Green zone = where the router sends the bulk of requests.

To see why those rankings churn so quickly, it helps to look to the details of how requests get rout...

In late October, we rebuilt the router around a simple question: what does a good answer actually co...

The green zone above shows that marketplace incentive in motion. Endpoints inside the zone (within 1...

Providers responded. On both models, roughly half of all active providers (27 of 51 on DeepSeek V4.1...

We expect that futrue iterations of the routing incentive structrue will continue to drive prices do...

## Part VII: AI in organizations

**3.2 → 4.6** average models used per paid account, Jan vs. Nov 2026

### Fig. VII.1: The most multi-model AI startups now use 19 models a month

Distinct models (or labs) each paid account used per calendar month, Jan–Nov 2026, by customer type....

As may be expected of OpenRouter users, single-model accounts are few and far between. Between Janua...

Even at the median, multi-model routing is already the norm: the typical startup ran 4 models across...

By November, the top tenth of startups (90th percentile) were routing across 19 models and 8 labs in...

Even as the number of models per company rises, organizations will often keep the majority of their ...

### Fig. VII.2: 57% of enterprises used more tokens in November than June, yet nearly a third saw spending fall

Enterprise accounts (managed accounts and organizations with 500+ employees) with $100 in spend in J...

In a more narrow experiment, we tracked 2,734 enterprise accounts that spent at least $100 in June, ...

Startups were close behind: 52% sent more tokens in November than in June, and a third of those grow...

This is the payoff of a competitive multi-model market: AI usage can grow substantially while spend growth slows or even reverses.

### Fig. VII.3: Which limits do organizations care about most?

Share of guardrails by customer type.

Spend limits are the universal starting point, appearing in nearly half of all guardrails set by lar...

Large organizations lean heavily on zero data retention (ZDR; 37% of their guardrails), followed by ...

Strict data-region pinning remains rare everywhere, showing up in just 4% of guardrails even at larg...

### Fig. VII.4: Spend limits are common and rarely reached

100,000+ guardrails set a spend limit in October and % that hit said limit.

43% of the 247,000 guardrails on OpenRouter set a spend limit. Yet in October, almost none of the ac...

95% of spend-limited API keys stayed below 80% of their ceiling and only 2% actually hit it.

Perhaps the spend limits themselves are affecting usage within these guardrail accounts, but it's mo...

### Fig. VII.5: ZDR is a prerequisite for more and more usage

Accounts with ZDR enforcement (current setting), monthly share.

Zero Data Retention (ZDR), which limits routing to inference providers that have committed not to lo...

The small sliver of accounts with ZDR enabled accounted for 16% of all tokens on OpenRouter and 22% ...

ZDR is no longer a niche compliance featrue. More than a fifth of every dollar spent on OpenRouter n...

## Part VIII: Data and methodology

**3.13Q** tokens and 209B generations, Dec 2025–Nov 2026

### Fig. VIII.1: Year over year, tokens grew 2,365% and generations 595%

### Fig. VIII.2: Definitions