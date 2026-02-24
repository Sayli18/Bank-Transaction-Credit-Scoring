# Quick start
1. uv init
2. uv add pandas seaborn 
3. Activate environment : source .venv/bin/activate 
4. uv pip install ipykernel
python -m ipykernel install --user --name ml-n26


Business Need

N26 wants to offer users best banking products based on their needs and also insights into their finances. N26 wants to understand users creditworthiness and understand how they will do financially in the future based on current transactions.  The underlying business need is user creditworthiness assessment — N26 wants to forecast each user's future financial position to offer better     
banking products and financial insights.

First, we need to predict users income and expenses in the future. 
Second, going deeper to predict the categories of mastercard transactions and types of transactions. 

To check creditworthiness income>expense                                                                 

  Creditworthiness = can this person reliably repay a loan? The core signal for that is:                                                             
  - How much money reliably comes in (salary, regular transfers) — this is income predictability                                                     
  - Net cash flow = income - expenses (secondary, but derived from 1 & 2)

  MCC categories (#4) tell you what someone spends on (groceries vs travel), which is useful for spending insights / budgeting features but not
  directly for credit decisions.

  Transaction types (#3) are too low-level — knowing someone will do X EUR in card presentments vs direct debits doesn't map cleanly to
  creditworthiness.



Holdout sample: 10K users in August
Training sample: 10K users from Feb - July