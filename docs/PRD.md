# ModelHandoff PRD

Dec 25, 2026 · Anish Shirodkar

## Summary

ModelHandoff moves a company’s AI task from a rented model to a small one it owns, and shows with evidence that quality held up before switching.

It is open source and runs in the customer’s own AWS account. It records the old model’s work, trains a small replacement, tests it, then switches gradually with automatic rollback.

**Why it can be built for $0:** customers use their own cloud account and their own API keys. ModelHandoff never pays for their computing.

**First release:** a free kit that does the full loop on a laptop and Kaggle, for tasks that sort text or pull out fixed fields.

## Problem and why now

Companies build on AI models they don’t control, and those models keep getting switched off. [OpenAI’s schedule](https://developers.openai.com/api/docs/deprecations) shows the pattern:

- **December 15, 2026:** self-serve fine-tuning shut down.
- **January 14, 2027:** GPT-4.1, GPT-4.1 mini and GPT-4o mini shut down, along with fine-tuned versions of them.
- **April 1, 2027:** GPT-5.1 and GPT-5.4 nano shut down.

OpenAI generally promises only six months’ notice for its main models. Every shutdown forces the same work: choose a replacement, test it and hope nothing breaks.

Owning a small model ends that cycle for narrow, high-volume tasks. Y Combinator asks for this directly in its [Own Your Intelligence request](https://www.ycombinator.com/rfs), which includes carrying past work forward to each new base model.

The January wave is too close to build a business on. The bet is on the ones that follow.

## Customers and rivals

**First customer:** a small software team on AWS that runs one narrow AI task thousands of times a day. Examples are tagging tickets, sorting emails or reading fields from forms.

**Best later customer:** a company in a regulated field that can’t send its data to another vendor.

| Product | Compares models | Trains a replacement | Where it runs |
| --- | --- | --- | --- |
| [LLMShift](https://pypi.org/project/llmshift/0.1.2/) | Yes, and can shadow live traffic | Not described | Your machine, open source |
| [EvalShift](https://www.evalshift.dev/) | Yes, with a pass or fail verdict | Not described | Your machine, open source; paid cloud |
| [Overmind](https://www.overmindlab.ai/compare/openai-fine-tuning-alternatives) | Yes | Yes | Its platform; weights can be downloaded |
| [Experiential Labs](https://www.experientiallabs.ai/train) | Yes | Yes, and offers retraining on new base models | Its gateway; weights can be downloaded |
| [Bedrock distillation](https://docs.aws.amazon.com/bedrock/latest/userguide/model-distillation.html) | Partly | Yes | Inside Amazon Bedrock |
| **ModelHandoff** | Yes | Yes | The customer’s AWS account, open source |

Comparing models is already free and common, so it can’t be the product by itself. The gap is the full loop in one open-source install that keeps data and model in the customer’s account.

This comes from a short search and vendor pages, not hands-on tests. Trying the first four is still to do.

## How it works

The old model keeps working until the new one has earned the job.

*Diagram: Nothing switches until the new model passes its exam (one handoff from old model to new · a failed exam means more recorded answers and another try)*

Old model · does the job today\
Record · save real examples\
Train · a small open model\
Passes exam?\
no: record more and retrain\
yes\
Switch slowly · 5%, 50%, then all\
Watch quality · on live requests\
drops\
Roll back · to the old model\
Better model ships · recorded answers and tests are kept

Milestone 1 tested whether an old model's failures make the next move cheaper. They did not, so that claim is dropped.

## Product phases

| Phase | What the customer gets | Who pays for computing | Move on when |
| --- | --- | --- | --- |
| 1. Local kit | Record, train, test and get a report, all from one command-line tool | Nobody: laptop and Kaggle | 10 outside people run it on their own data |
| 2. AWS install | The same loop as a live system, with gradual switching and rollback | The customer; credits cover our demo | 3 teams use it on a real task |
| 3. Paid product | Team dashboard, approvals, audit history and support | The customer | A team pays |

**Build order:** the AWS install (phase 2) is built before the local kit and outside users (phase 1). This is a deliberate choice. It starts only if milestone 2 passes overall and no required group fails. The phase 1 goal of 10 outside users still applies, but it no longer has to come first.

The core stays free and open source in every phase. Phase 3 pricing is untested; the first guess is a monthly fee per live task.

**Not planned before phase 3:** chatbots and other open-ended writing, images or audio, clouds other than AWS, and hosting models for customers.

## Phase 1 requirements

| ID | The kit must | Done when |
| --- | --- | --- |
| R1 | Record calls through an OpenAI-compatible proxy, or import a log file | An app needs only a new base URL to start recording |
| R2 | Remove secrets and personal details before saving | Planted test keys, emails and phone numbers never reach the disk |
| R3 | Lock away a test set first | No test example, or near-copy of one, appears in training data |
| R4 | Train a small open model | The same setup file works on a laptop, Colab and Kaggle |
| R5 | Give a pass, fail or not-enough-data verdict | The same inputs always give the same verdict |
| R6 | Write a one-page report | It shows accuracy, cost, speed and the 20 worst mistakes |
| R7 | Keep recorded answers and locked tests for the next base model | A second model can be trained without collecting new data |
| R8 | Keep everything local | Network logs show calls only to the model provider the user chose |
| R9 | Warn about provider rules before training | The user must confirm their provider allows this use of its outputs |
| R10 | Include a free demo | It runs start to finish with a local model and no API key |
| R11 | Ask a person to check only what matters | The checking screen shows disagreements plus 50 random agreements, and hides which model answered |

## How the verdict is decided

The new model passes only if it is very unlikely to be worse than the old one by more than an agreed margin.

1. Both models answer the same locked test examples.
2. Where they give the same answer, nobody labels anything. Both are right or both are wrong, so the gap between them doesn’t change.
3. A person checks only the examples where the answers differ, without seeing which model gave which answer.
4. The kit works out the accuracy gap and its 95% confidence range.
5. **Pass:** the whole range is above the margin, such as −2 points. **Fail:** the whole range is below it. **Not enough data:** anything else.
6. Important groups, such as refund requests, are checked separately so an average can’t hide them. A question belongs to a group if either model's answer does, so groups need no extra labels.

A tighter promise needs more examples:

| Allowed drop | Test examples needed | Answers a person checks |
| --- | --- | --- |
| 5 points | About 310 | 31 to 40 |
| 3 points | About 870 | 87 to 113 |
| 2 points | About 1,960 | 196 to 255 |

These counts assume two equally good models where only one is right on 10% of examples. They give about an 80% chance of a pass. The higher checking counts add 3% of examples where both models are wrong in different ways.

If only one model is right on 20% of examples, the chance of a pass drops to about 50%. The kit measures disagreement first, then says how many more examples it needs.

**Two limits of this shortcut**

- It works only when answers can be compared exactly, such as labels and fixed fields.
- It hides mistakes both models share. A person therefore also checks 50 random examples where the models agree. If none is wrong, the shared mistake rate is likely below about 6%.

## AWS system (phase 2)

One command installs the full loop in the customer’s account, and one command removes it.

*Diagram: Saved data and the new model stay in the customer’s account (phase 2 on AWS · installed in the customer's account)*

Customer’s AWS account\
Customer’s app · changes one address\
Old model provider · used until the switch is done\
API Gateway · receives every request\
Lambda: router · picks the old or new model\
New small model · host depends on model size\
S3 · cleaned examples and tests\
DynamoDB · traffic split and verdicts\
SageMaker registry · keeps every model version\
Lambda: exam · scores and gives the verdict\
Step Functions · train, exam, switch, undo\
SageMaker training · stops when the job ends\
CDK installs and removes it · CloudWatch watches quality · Secrets Manager holds keys

**Services and their jobs**

| AWS service | Job |
| --- | --- |
| API Gateway | Receives every request from the customer’s app |
| Lambda | Routes requests and scores the exam; never hosts the language model |
| S3 | Stores cleaned examples, test sets and model files |
| DynamoDB | Holds the traffic split, verdicts and approvals |
| Step Functions | Runs train, exam, switch and undo in order |
| SageMaker | Trains models, keeps versions and hosts them |
| Bedrock Custom Model Import | Hosts larger models as an alternative to SageMaker |
| CloudWatch | Tracks quality, speed and errors, and raises alarms |
| Secrets Manager | Holds the old provider’s API key |
| IAM | Limits what each part can reach |
| CDK | Installs and removes the system |

**Where the new model runs**

| Model | Host | Trade-off |
| --- | --- | --- |
| Classifier or very small language model that fits in 6 GB of memory | [SageMaker Serverless Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html) | No servers to run, but CPU only and slow on the first request after a quiet spell |
| 3B to 8B language model, uneven traffic | [Bedrock Custom Model Import](https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html) | No servers to run, but only certain model families and 4 regions; CloudFormation can’t set it up, so the installer needs an extra step |
| 3B to 8B language model, steady traffic | SageMaker real-time endpoint with a GPU | Fast and predictable, but bills every hour it is up |

Phase 2 starts with the first row only. The other two follow when a real customer needs them.

**Safety rules**

- If the new model fails or times out, the router uses the old one while it is still available.
- A quality alarm returns all traffic to the old model without waiting for a person.
- A person must approve each increase in traffic.
- Before the old provider shuts down, the kit warns that rollback will then mean an earlier small model.

**The $0 demo** uses a small CPU model on serverless hosting, with weights trained on Kaggle. It runs the gradual switch and rollback, then deletes itself.

A short GPU run is optional. [Some AWS instance limits start at zero](https://repost.aws/knowledge-center/sagemaker-resource-limit-exceeded-error) and need approval, so the demo can’t depend on one.

## The $0 plan

Phases 1 and 2 can be built without spending money, as long as nothing is hosted around the clock.

| Need | Free way | Limit to respect |
| --- | --- | --- |
| Old model for testing | An open model through Ollama, on Kaggle's free GPU | It stands in for a paid model; say so in results |
| Training | Kaggle and Colab GPUs | Session and weekly limits, so keep models small |
| Code, tests and downloads | Public GitHub repository and PyPI | Code must be public |
| Website and docs | GitHub Pages | Static pages only |
| AWS demo | AWS Free plan credits | [Up to $200, for up to 6 months, new customers only](https://aws.amazon.com/free/faqs/) |
| Customer computing | The customer’s own account | Show a cost estimate before every install |

**Rules**

- Open the AWS account only when phase 2 starts, after milestone 2 has passed, and stay on the Free plan.
- Never leave a model endpoint running. The demo starts, runs and deletes itself.
- No paid API calls. Users bring their own keys.
- If a step needs money, it waits until a customer or investor pays for it.

**What $0 can’t cover:** forming a company, legal advice and a custom domain. None is needed for phases 1 and 2.

## Milestones

1. **Test failure reuse. Done: failed.** On Banking77, random examples beat every blend containing the old model's failures, at every size up to 1,400. The claim is dropped.
2. **Prove an owned model can match.** Run the owned-model test below. *Full pass:* the new model is within 3 points of the old one overall and within 5 points in every required group, and a deliberately bad model fails. If it passes overall and no required group fails, but a group has too little data, that group is unproven and stays on the old model. That is not a full pass.
3. **Ship the AWS install.** Start only if milestone 2 passes overall and no required group fails. *Pass:* one command installs it, a deliberately bad model is blocked, and removal leaves nothing billing.
4. **Release the kit.** Publish the code, the demo and an honest results page. *Pass:* a stranger finishes the demo in under 30 minutes without help.
5. **Find real users.** Talk to at least 10 who try it. *Pass:* 10 people run it on their own data.
6. **Turn use into a company.** *Pass:* 3 teams use it on a real task and one agrees to pay.

Y Combinator's Summer 2027 deadline is April 26, 2027. Apply if milestone 5 is done by then.

**The owned-model test**

- A free open model with a fixed prompt plays the old model on CLINC150.
- A small classifier learns only from its recorded answers, never from true labels.
- Both answer the same locked exam once, with a paired 95% range. The margin is 3 points overall and 5 points for each required group.
- Checking only disagreements must give the same verdict as checking every true label.
- Report speed and computing cost per 1,000 requests for both.
- If the test fails, or the overall result is "not enough data", do not start AWS.

## Risks and open questions

| Risk | Response |
| --- | --- |
| Funded rivals add an own-account install | Stay open source and neutral; earn trust with public results |
| Large models get so cheap that switching isn’t worth it | Sell control and privacy first, savings second |
| Provider rules block training on their outputs | Support only narrow tasks, warn users and prefer human-checked labels |
| Teams won’t trust a new tool with live traffic | Start with reports only; live switching comes in phase 2 |
| One person can’t cover it all | Keep to two task types until 10 people use it; look for a co-founder who can sell |

**Provider rules matter here.** [Anthropic](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model.md) allows its outputs to train tools such as classifiers and data extraction, but not competing general models. [OpenAI’s terms](https://www.openai.com/policies/terms-of-use/) bar using output to build competing models. Get legal advice before phase 3.

**Open questions**

- [ ] Is the name ModelHandoff free? PyPI and npm had no package with this name on December 25, 2026. GitHub and trademarks still need checking.
