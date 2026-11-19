# Learning to Allocate Among Multiple Agentic Compute Budgets

## Background

Binary routing asks whether to stop after a cheap forecast or invoke one more expensive workflow. A deployed system usually faces a richer decision. It may answer directly, use a small delegation budget, or spend more compute on a difficult question. The best choice depends on both the expected quality gain and the cost of the action.

Chapter 3 showed that fixed increases in compute have diminishing and sometimes non-monotone returns, while adaptive routing occupies a favorable cost-quality frontier. Its selective-delegation analysis compared one direct and one routed configuration. This project extends that analysis to explicit allocation among several compute budgets.

All candidate actions were already run in the underlying experiments. Students work with logged forecasts, costs, and outcomes and do not need API access or a cluster.

## Research question

**Can a learned policy choose among several agentic compute budgets and improve the held-out forecasting quality-cost frontier relative to any fixed budget or binary router?**

The clean primary action set contains three configurations with matched coverage for all 1,099 headline model-question pairs:

1. `direct_D0_T2`: direct forecast with no delegation;
2. `routed_D2_T2`: Orchestrator with delegation budget `D=2`; and
3. `routed_D3_T2`: Orchestrator with delegation budget `D=3`.

The action label and theoretical budgets are known before selection. The action's realized forecast, Brier score, token use, and cost are outcomes and cannot be used to choose that action on a held-out question.

For a cost penalty `lambda`, one useful policy objective is to minimize

`Brier(action) + lambda * agent_cost(action)`.

Sweeping `lambda` produces a cost-quality frontier. A budget-constrained alternative selects actions to minimize expected Brier score subject to a limit on average agent-side cost.

## Data

The core long-format table contains 3,297 rows: three actions for each of 1,099 model-question contexts. The context fields include the direct probability, direct uncertainty, external market signal, question metadata, and cheap-run usage measures. Each development row also contains the selected action's forecast, realized Brier score, correctness, and cost.

An optional table contains 6,199 logged rows across six actions after restriction to the 1,099 headline contexts, including `D=0,T=1`, `D=2,T=1`, and `D=5,T=2`. Coverage is incomplete for some Gemini, DeepSeek, and `D=5` runs. Missing actions are unobserved, not failures. The optional table should be used only with an explicit missing-data and comparability strategy.

The chronological question-level split contains 151 training, 34 validation, and 43 test questions. Test action outcomes and realized costs are withheld. The test template lists the eligible actions for each context; students submit predicted action values or a policy score, and final policy outcomes are computed with an instructor-held answer key.

## Objectives

The project should answer:

1. whether adaptive multi-budget selection dominates the best fixed action;
2. whether a three-action policy improves on the binary direct-versus-`D=2` router;
3. whether a shared policy transfers across base-model families; and
4. how policy conclusions change with the cost penalty or budget.

The project is an offline policy-selection study, not a contextual-bandit experiment. Most candidate actions were deliberately evaluated, and the core table provides matched action outcomes. Claims should remain predictive because configurations generally have one stochastic realization per context.

## Suggested work plan

### 1. Audit the action matrix

Verify that the three core actions are present for every included model-question pair. Examine action costs, Brier distributions, and how often each action is ex-post best. Confirm that all rows for a question share one split and that test outcome fields are blank in the student data.

### 2. Establish fixed and oracle references

Report each fixed action, random action assignment, and the existing binary policy baselines. An ex-post oracle that selects the lowest realized Brier or utility may be shown only as an unattainable reference. It uses information unavailable at routing time.

### 3. Choose a policy-learning formulation

Students may use one or combine several approaches:

- **Outcome modeling:** predict Brier score and cost for every action, then select the action with lowest predicted penalized loss.
- **Incremental modeling:** predict each routed action's Brier improvement relative to the direct action.
- **Pairwise ranking:** learn which of two actions has lower penalized loss for a context.
- **Cost-sensitive classification:** define the development-optimal action for selected penalties and learn that decision rule.

Appropriate algorithms include regularized linear models, random forests, gradient-boosted trees, and low-capacity multi-output models. Students should explain how they handle the repeated action rows for one context and how model selection respects question groups.

### 4. Produce policies, not only prediction metrics

Evaluate policies over a grid of cost penalties or average budgets. A useful policy must return one eligible action per model-question context. Report mean Brier score, mean agent-side cost, accuracy, log loss, and action shares. Plot the held-out quality-cost curve against all fixed actions and the binary router.

### 5. Test transfer and heterogeneity

Compare a shared policy with model-specific policies. Use leave-one-model-out experiments to test whether allocation rules transfer to an unseen base-model family. Examine whether the preferred budget varies with direct uncertainty, market disagreement, source, or model family.

### 6. Treat incomplete optional actions carefully

The six-action table is an extension, not the primary analysis. Reasonable approaches include restricting comparisons to complete cells, modeling only actions with adequate coverage, or reporting separate results for the three fully covered model families. Do not impute missing action outcomes as zero, failure, or average performance without a defensible identification argument.

## Evaluation protocol

Fit preprocessing and prediction models on training data, choose hyperparameters and cost penalties on validation data, and submit a frozen policy for the test set. Because each question appears under several models and actions, resampling and confidence intervals must cluster at the question level.

The primary comparison is policy-level mean Brier score versus mean agent-side cost. Total pipeline cost is a secondary deployment sensitivity because the router directly controls the agent-side action but not the shared contamination-filter implementation. Report uncertainty around differences from the strongest fixed and binary baselines.

## Freedom and expected contribution

The project specifies the action set, information boundary, and evaluation protocol but leaves the learning method open. Students may propose constrained optimization, uncertainty-aware action selection, or a shared model with action interactions. Complexity must remain appropriate for 228 unique questions.

A successful result would extend Chapter 3 from evidence about selective delegation to an explicit policy for allocating different compute budgets. Cross-model transfer would strengthen the contribution by showing that the rule is not tied to one base model. Even if the learned policy fails to beat a binary router, the result would identify how much decision complexity the available data can support.

## Deliverables

1. Reproducible construction of the context-action training matrix.
2. Fixed-action, random, binary-router, and oracle reference results.
3. At least two justified policy-learning formulations.
4. Held-out quality-cost frontiers across penalties or budgets.
5. Shared-versus-model-specific and leave-one-model-out analyses.
6. A test submission containing one chosen action or predicted value for each eligible action.
7. A report that documents missing-action handling and distinguishes predictive from causal claims.

The final goal is to determine whether learned allocation across several compute budgets yields a reproducible improvement over both uniform spending and binary routing.
