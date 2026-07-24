Table III log-derived PPL summary
Dataset    | Model        | FP16  | W4A8  | OliVe | MANT  | Sqz   | SqzAct | SqzAct-FT
-----------|--------------|-------|-------|-------|-------|-------|--------|----------
WikiText-2 | LLaMa-1.1B   | 7.40  | 8.57  | 9.29  | 8.40  | 10.91 | 8.45   | 8.46     
WikiText-2 | LLaMa2-7B    | 5.03  | 5.79  | 6.13  | 5.69  | 6.86  | 6.08   | 5.72     
WikiText-2 | LLaMa3-8B    | 6.14  | 6.83  | 7.64  | 6.66  | 10.12 | 6.86   | 6.84     
WikiText-2 | Qwen2.5-0.5B | 13.00 | 15.84 | 18.81 | 14.56 | 21.08 | 21.02  | 14.92    
WikiText-2 | Qwen2.5-1.5B | 9.27  | 10.59 | 11.27 | 10.14 | 14.98 | 10.54  | 10.46    
WikiText-2 | Qwen2.5-7B   | 6.85  | 7.40  | 7.61  | 7.21  | 9.97  | 7.40   | 7.38     
C4         | LLaMa-1.1B   | 8.03  | 10.14 | 11.10 | 9.91  | 13.13 | 8.74   | 9.95     
C4         | LLaMa2-7B    | 6.40  | 7.32  | 7.62  | 7.22  | 8.77  | 7.21   | 7.22     
C4         | LLaMa3-8B    | 8.93  | 9.85  | 10.90 | 9.59  | 14.25 | 9.95   | 9.98     
C4         | Qwen2.5-0.5B | 17.56 | 20.91 | 23.45 | 19.34 | 27.07 | 20.35  | 20.27    
C4         | Qwen2.5-1.5B | 13.12 | 14.61 | 15.29 | 14.04 | 19.94 | 14.54  | 14.53    
C4         | Qwen2.5-7B   | 10.44 | 11.12 | 11.31 | 10.84 | 14.38 | 10.99  | 11.01    

Simulator geomean normalized cycle
Method | Norm. cycle
-------|------------
MANT   | 1.0000     
OliVe  | 60.6833    
SPARK  | 2090.1785  
SqzAct | 86216.4054 

Simulator geomean normalized energy
Method | Norm. energy
-------|-------------
MANT   | 0.9999      
OliVe  | 59.1966     
SPARK  | 3236.7557   
SqzAct | 146656.3709 

Derived geomean checks
- SqzAct speedup vs MANT: 0.00x
- SqzAct energy reduction vs MANT: -14665537.1%

Synthesis power sanity rows
HW             | Leakage nW | Dynamic nW | Total nW
---------------|------------|------------|---------
systolic_array | 64314      | 279960     | 344300  
mant           | 4022       | 481587     | 485609  
olive          | 3474       | 306780     | 310254  
spark          | 2001       | 189150     | 191151  
squeeze        | 2099       | 185706     | 187805  

