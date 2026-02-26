# Core
install.packages(c("quantmod","xts","zoo","PerformanceAnalytics","tseries"))

# Volatility models
install.packages("rugarch")

# Backtesting helpers
install.packages("FinTS")  # optional utilities

# ML (optional)
install.packages(c("xgboost","Matrix"))

library(quantmod)
library(xts)
library(zoo)
library(PerformanceAnalytics)
library(rugarch)
library(xgboost)
library(Matrix)


r <- read.csv("Return.csv")
attach(r)


ts.plot(ret, main="S&P 500 Daily Log Returns (1928–2023)", col="darkblue")
abline(h=0, col="red")

####################################
# Packages
install.packages("rugarch")
library(rugarch)

# Ensure ret is numeric vector for rugarch (it accepts vector)
r_vec <- as.numeric(ret)

# GARCH(1,1) with Student-t innovations (recommended for VaR)
spec_garch <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = c(1,1)),
  mean.model     = list(armaOrder = c(0,0), include.mean = TRUE),
  distribution.model = "std"
)

fit_garch <- ugarchfit(spec = spec_garch, data = r_vec, solver = "hybrid")

# Show estimated parameters
show(fit_garch)
coef(fit_garch)


class(ret)
str(ret)


#Calculate conditional volatility (sigma)

sigma_t <- sigma(fit_garch)     # conditional SD
mu_t    <- fitted(fit_garch)    # conditional mean (in-sample)

# Put back into xts with the same dates as ret
# If ret is xts:
sigma_xts <- sigma_t
mu_xts    <- mu_t

colnames(sigma_xts) <- "sigma_garch"
colnames(mu_xts)    <- "mu_garch"

dev.new()
plot(sigma_xts, main="GARCH(1,1) Conditional Volatility (sigma_t)")





# Extract degrees of freedom (nu) from the fitted Student-t
nu <- coef(fit_garch)["shape"]

# 5% quantile of Student-t
q05 <- qt(0.05, df = nu)

# VaR as a POSITIVE loss threshold
VaR_95 <- -(mu_xts + sigma_xts * q05)
colnames(VaR_95) <- "VaR95_garch"

plot(ret, main="Returns and 95% VaR (GARCH-t)", ylab="Return")
lines(-VaR_95, lty=2)   # threshold in return space
abline(h=0)


exceed <- ret < -VaR_95
table(exceed)
mean(exceed)  # should be near 0.05 (in-sample)


# Align series
data_bt <- na.omit(merge(ret, VaR_95))
colnames(data_bt) <- c("r", "VaR")

# Exceedance indicator
I <- ifelse(data_bt$r < -data_bt$VaR, 1, 0)

Tn <- length(I)
N  <- sum(I)
phat <- N / Tn

cat("Total observations:", Tn, "\n")
cat("Number of exceedances:", N, "\n")
cat("Empirical exceedance rate:", phat, "\n")


alpha <- 0.05

LR_uc <- -2 * (
  (Tn-N)*log(1-alpha) + N*log(alpha) -
    ((Tn-N)*log(1-phat) + N*log(phat))
)

p_uc <- 1 - pchisq(LR_uc, df = 1)

cat("Kupiec LR statistic:", LR_uc, "\n")
cat("Kupiec p-value:", p_uc, "\n")

#p-value > 0.05 → VaR passes unconditional coverage

#p-value < 0.05 → incorrect violation frequency



# Lag indicator
I_lag <- I[-Tn]
I_now <- I[-1]

n00 <- sum(I_lag==0 & I_now==0)
n01 <- sum(I_lag==0 & I_now==1)
n10 <- sum(I_lag==1 & I_now==0)
n11 <- sum(I_lag==1 & I_now==1)

pi0 <- n01 / (n00 + n01)
pi1 <- n11 / (n10 + n11)
pi  <- (n01 + n11) / (n00 + n01 + n10 + n11)

LR_ind <- -2 * log(
  ((1-pi)^(n00+n10) * pi^(n01+n11)) /
    ((1-pi0)^n00 * pi0^n01 * (1-pi1)^n10 * pi1^n11)
)

p_ind <- 1 - pchisq(LR_ind, df = 1)

cat("Christoffersen Independence LR:", LR_ind, "\n")
cat("Independence p-value:", p_ind, "\n")

#p-value > 0.05 → VaR passes both frequency + independence

#p-value < 0.05 → model rejected


alpha <- 0.05

# Align
dat <- na.omit(merge(ret, VaR_95))
colnames(dat) <- c("r", "VaR")

# Exceedance indicator
I <- ifelse(dat$r < -dat$VaR, 1, 0)

# Quantile loss series
QL <- (alpha - I) * (dat$r + dat$VaR)

# Results
QL_mean <- mean(QL)
QL_sum  <- sum(QL)

cat("Mean Quantile Loss:", QL_mean, "\n")
cat("Sum Quantile Loss:", QL_sum, "\n")


#################### EGARCH ####################################

library(rugarch)

# EGARCH(1,1) specification
spec_egarch <- ugarchspec(
  variance.model = list(model = "eGARCH", garchOrder = c(1,1)),
  mean.model     = list(armaOrder = c(0,0), include.mean = TRUE),
  distribution.model = "std"   # Student-t
)

# Fit model
fit_egarch <- ugarchfit(
  spec = spec_egarch,
  data = as.numeric(ret),
  solver = "hybrid"
)

# Show results
show(fit_egarch)
coef(fit_egarch)


sigma_egarch <- sigma(fit_egarch)    # conditional standard deviation
mu_egarch    <- fitted(fit_egarch)   # conditional mean


sigma_egarch_xts <- sigma_egarch
mu_egarch_xts    <- mu_egarch

colnames(sigma_egarch_xts) <- "sigma_egarch"


plot(sigma_egarch_xts, main="EGARCH(1,1) Conditional Volatility")


nu <- coef(fit_egarch)["shape"]

# 5% quantile
q05 <- qt(0.05, df = nu)

# VaR as positive loss threshold
VaR_egarch_95 <- -(mu_egarch_xts + sigma_egarch_xts * q05)
colnames(VaR_egarch_95) <- "VaR95_egarch"

plot(ret, main="Returns and 95% VaR (EGARCH-t)")
lines(-VaR_egarch_95, lty=2)
abline(h=0)


dat_e <- na.omit(merge(ret, VaR_egarch_95))
colnames(dat_e) <- c("r","VaR")

exceed_e <- dat_e$r < -dat_e$VaR

mean(exceed_e)   # should be close to 0.05 in-sample
sum(exceed_e)


backtest_var_uc_cc <- function(ret, VaR, alpha = 0.05) {
  # ret: returns (xts/zoo/numeric)
  # VaR: VaR series (same frequency). VaR is POSITIVE loss threshold.
  # alpha: tail probability (0.05 for 95% VaR)
  
  # Align and remove NA
  dat <- na.omit(merge(ret, VaR))
  r <- as.numeric(dat[,1])
  v <- as.numeric(dat[,2])
  
  # Exceedances: r_t < -VaR_t
  I <- ifelse(r < -v, 1, 0)
  Tn <- length(I)
  N  <- sum(I)
  phat <- N / Tn
  
  # ---- Kupiec Unconditional Coverage ----
  # Handle edge cases: phat=0 or 1 makes log(0)
  if (phat == 0 || phat == 1) {
    LR_uc <- NA
    p_uc  <- NA
  } else {
    LR_uc <- -2 * ( (Tn-N)*log(1-alpha) + N*log(alpha) -
                      ((Tn-N)*log(1-phat) + N*log(phat)) )
    p_uc <- 1 - pchisq(LR_uc, df = 1)
  }
  
  # ---- Christoffersen Independence ----
  I_lag <- I[-Tn]
  I_now <- I[-1]
  
  n00 <- sum(I_lag==0 & I_now==0)
  n01 <- sum(I_lag==0 & I_now==1)
  n10 <- sum(I_lag==1 & I_now==0)
  n11 <- sum(I_lag==1 & I_now==1)
  
  # Transition probabilities
  pi0 <- ifelse((n00+n01)==0, NA, n01/(n00+n01))
  pi1 <- ifelse((n10+n11)==0, NA, n11/(n10+n11))
  pi  <- (n01+n11)/(n00+n01+n10+n11)
  
  # If any probability is 0/1 or NA -> LRind undefined (no clustering info)
  if (any(is.na(c(pi0,pi1,pi))) || any(c(pi0,pi1,pi) %in% c(0,1))) {
    LR_ind <- NA
    p_ind  <- NA
  } else {
    L0 <- (1-pi)^(n00+n10) * (pi)^(n01+n11)
    L1 <- (1-pi0)^n00 * (pi0)^n01 * (1-pi1)^n10 * (pi1)^n11
    LR_ind <- -2 * log(L0 / L1)
    p_ind  <- 1 - pchisq(LR_ind, df = 1)
  }
  
  # ---- Conditional Coverage ----
  if (is.na(LR_uc) || is.na(LR_ind)) {
    LR_cc <- NA
    p_cc  <- NA
  } else {
    LR_cc <- LR_uc + LR_ind
    p_cc  <- 1 - pchisq(LR_cc, df = 2)
  }
  
  list(
    T = Tn,
    exceedances = N,
    exceed_rate = phat,
    LR_uc = LR_uc, p_uc = p_uc,
    LR_ind = LR_ind, p_ind = p_ind,
    LR_cc = LR_cc, p_cc = p_cc,
    transitions = c(n00=n00, n01=n01, n10=n10, n11=n11)
  )
}


bt_egarch <- backtest_var_uc_cc(ret, VaR_egarch_95, alpha = 0.05)

bt_egarch

cat("Observations:", bt_egarch$T, "\n")
cat("Exceedances:", bt_egarch$exceedances, "\n")
cat("Exceedance rate:", round(bt_egarch$exceed_rate, 4), "\n\n")

cat("Kupiec UC: LR =", bt_egarch$LR_uc, " p =", bt_egarch$p_uc, "\n")
cat("Christoffersen IND: LR =", bt_egarch$LR_ind, " p =", bt_egarch$p_ind, "\n")
cat("Christoffersen CC: LR =", bt_egarch$LR_cc, " p =", bt_egarch$p_cc, "\n\n")

alpha <- 0.05

# Align
dat_e <- na.omit(merge(ret, VaR_egarch_95))
colnames(dat_e) <- c("r", "VaR")

# Exceedance indicator
I_e <- ifelse(dat_e$r < -dat_e$VaR, 1, 0)

# Quantile loss
QL_egarch <- (alpha - I_e) * (dat_e$r + dat_e$VaR)

# Results
mean_QL_egarch <- mean(QL_egarch)
sum_QL_egarch  <- sum(QL_egarch)

cat("EGARCH Mean Quantile Loss:", mean_QL_egarch, "\n")
cat("EGARCH Sum Quantile Loss:", sum_QL_egarch, "\n")

################### GJR-GARCH #######################################


library(rugarch)
library(xts)

# GJR-GARCH(1,1) with Student-t innovations
spec_gjr <- ugarchspec(
  variance.model = list(model = "gjrGARCH", garchOrder = c(1,1)),
  mean.model     = list(armaOrder = c(0,0), include.mean = TRUE),
  distribution.model = "std"
)

fit_gjr <- ugarchfit(
  spec = spec_gjr,
  data = as.numeric(ret),
  solver = "hybrid"
)

show(fit_gjr)
coef(fit_gjr)


sigma_gjr <- sigma(fit_gjr)
mu_gjr    <- fitted(fit_gjr)

# If ret is xts, attach dates
if (inherits(ret, "xts") || inherits(ret, "zoo")) {
  sigma_gjr_xts <- xts(sigma_gjr, order.by = index(ret))
  mu_gjr_xts    <- xts(mu_gjr,    order.by = index(ret))
} else {
  sigma_gjr_xts <- sigma_gjr
  mu_gjr_xts    <- mu_gjr
}

colnames(sigma_gjr_xts) <- "sigma_gjr"
colnames(mu_gjr_xts)    <- "mu_gjr"

plot(sigma_gjr_xts, main="GJR-GARCH(1,1) Conditional Volatility")

alpha <- 0.05

# degrees of freedom (nu)
nu <- coef(fit_gjr)["shape"]

# 5% quantile of Student-t
q05 <- qt(alpha, df = nu)

# VaR as positive loss threshold
VaR_gjr_95 <- -(mu_gjr_xts + sigma_gjr_xts * q05)
colnames(VaR_gjr_95) <- "VaR95_gjr"

plot(ret, main="Returns and 95% VaR (GJR-GARCH-t)")
lines(-VaR_gjr_95, lty=2)
abline(h=0)


bt_gjr <- backtest_var_uc_cc(ret, VaR_gjr_95, alpha = 0.05)
bt_gjr

alpha <- 0.05

dat_gjr <- na.omit(merge(ret, VaR_gjr_95))
colnames(dat_gjr) <- c("r","VaR")

I_gjr <- ifelse(dat_gjr$r < -dat_gjr$VaR, 1, 0)

QL_gjr <- (alpha - I_gjr) * (dat_gjr$r + dat_gjr$VaR)

cat("GJR Mean Quantile Loss:", mean(QL_gjr), "\n")
cat("GJR Sum Quantile Loss:", sum(QL_gjr), "\n")

#################################
########### NNAR ######################

library(forecast)
library(xts)
library(zoo)

# ret is your daily return series (xts recommended)
ret <- na.omit(ret)

# volatility proxy
y <- ret^2
#colnames(y) <- "r2"

library(forecast)

roll_nnar_vol <- function(y_obj, window = 2000, p = 10, P = 0, size = 5, repeats = 20) {
  # y_obj can be xts/zoo OR numeric
  
  is_ts <- inherits(y_obj, "xts") || inherits(y_obj, "zoo")
  
  y_vec <- as.numeric(y_obj)
  n <- length(y_vec)
  
  if (n <= window + 1) {
    stop(paste0("Not enough data: length(y) = ", n,
                " but window = ", window,
                ". Choose smaller window."))
  }
  
  yhat <- rep(NA_real_, n)
  
  for (t in seq.int(from = window, to = n - 1, by = 1)) {
    start_i <- t - window + 1
    train <- y_vec[start_i:t]
    
    # skip bad windows
    if (any(!is.finite(train)) || is.na(tail(train, 1))) next
    
    fit <- nnetar(ts(train, frequency = 1), p = p, P = P, size = size, repeats = repeats)
    fc  <- forecast(fit, h = 1)
    yhat[t + 1] <- as.numeric(fc$mean[1])
  }
  
  yhat <- pmax(yhat, 0)
  
  # Return same type as input
  if (is_ts) {
    # make sure index is time-based
    idx <- zoo::index(y_obj)
    if (!inherits(idx, c("Date","POSIXct","POSIXt"))) {
      # fallback: numeric index converted to Date starting at 1970-01-01
      idx <- as.Date(seq_len(n), origin = "1970-01-01")
    }
    return(xts::xts(yhat, order.by = idx))
  } else {
    return(yhat)  # numeric vector
  }
}

# y can be xts OR numeric
window <- min(2000, length(as.numeric(y)) - 2)
yhat_nnar <- roll_nnar_vol(y, window = window, p = 10, size = 5, repeats = 20)



alpha <- 0.05
z05 <- qnorm(alpha)

sigma_nnar <- sqrt(pmax(yhat_nnar, 0))

# If you want mu = 0:
VaR_nnar_95 <- -(0 + sigma_nnar * z05)   # positive loss threshold


bt_nnar <- backtest_var_uc_cc(ret, VaR_nnar_95, alpha = 0.05)
bt_nnar


alpha <- 0.05
dat_nnar <- na.omit(merge(ret, VaR_nnar_95))
colnames(dat_nnar) <- c("r","VaR")

I <- ifelse(dat_nnar$r < -dat_nnar$VaR, 1, 0)
QL_nnar <- (alpha - I) * (dat_nnar$r + dat_nnar$VaR)

mean(QL_nnar)

sum(QL_nnar)
############################### NN #############################
# install.packages("neuralnet")
library(neuralnet)

# Ensure it's a data.frame with correct names
r <- as.data.frame(r)

# If your first column is return but not named "ret", rename it:
# names(r)[1] <- "ret"

# Define variables
y <- "ret"
x <- c("ltr","tbl","dy","de","bm","tms","dfy","dfr","infl","ntis")

# Basic NA handling
r <- r[, c(y, x)]
r <- na.omit(r)


n <- nrow(r)
train_size <- floor(0.8 * n)

train <- r[1:train_size, ]
test  <- r[(train_size+1):n, ]



# Scale using training set parameters only
train_scaled <- train
test_scaled  <- test

# Save scaling params for each column
scale_params <- lapply(train, function(col) list(mu = mean(col), sd = sd(col)))

scale_with <- function(vec, mu, sd) (vec - mu) / sd
unscale_with <- function(vec, mu, sd) vec * sd + mu

for (nm in names(train)) {
  mu <- scale_params[[nm]]$mu
  sd <- scale_params[[nm]]$sd
  train_scaled[[nm]] <- scale_with(train[[nm]], mu, sd)
  test_scaled[[nm]]  <- scale_with(test[[nm]],  mu, sd)
}


fml <- as.formula(paste(y, "~", paste(x, collapse = " + ")))

set.seed(123)

nn <- neuralnet(
  formula = fml,
  data    = train_scaled,
  hidden  = 10,          # one hidden layer with 10 neurons
  linear.output = TRUE,  # regression
  act.fct = "logistic",  # default; you can also try "tanh"
  stepmax = 1e7,
  lifesign = "minimal"
)

# Optional: plot(nn)


#######
pred_scaled <- compute(nn, test_scaled[, x])$net.result
pred_scaled <- as.vector(pred_scaled)

# Unscale predictions back to original return units
mu_y <- scale_params[[y]]$mu
sd_y <- scale_params[[y]]$sd
pred_ret <- unscale_with(pred_scaled, mu_y, sd_y)

actual_ret <- test[[y]]
resid <- actual_ret - pred_ret


#######
window <- 60

vol <- rep(NA_real_, length(resid))
for (i in seq_along(resid)) {
  if (i >= window) vol[i] <- sd(resid[(i-window+1):i])
}

# Align result as a data.frame
out <- data.frame(
  date_index = (train_size+1):n,
  actual_ret = actual_ret,
  pred_ret   = pred_ret,
  resid      = resid,
  vol        = vol
)



alpha <- 0.05
z <- qnorm(alpha)

VaR_95 <- out$pred_ret + out$vol * z
out$VaR_95 <- VaR_95


kupiec_christoffersen <- function(actual, VaR, alpha = 0.05) {
  # Remove NAs (common because of rolling vol window)
  ok <- is.finite(actual) & is.finite(VaR)
  x  <- actual[ok]
  v  <- VaR[ok]
  
  # hits: 1 if violation, 0 otherwise
  hit <- as.integer(x < v)
  
  Tn <- length(hit)
  x1 <- sum(hit)          # number of violations
  x0 <- Tn - x1
  
  # ---------- Kupiec Unconditional Coverage (LRuc) ----------
  # Likelihood under null p=alpha and under alternative p̂=x1/Tn
  phat <- if (Tn > 0) x1 / Tn else NA_real_
  
  # handle boundary cases safely
  logL_null <- x1 * log(alpha) + x0 * log(1 - alpha)
  
  if (x1 == 0) {
    logL_alt <- x0 * log(1 - 0)  # phat=0 -> log(1)=0
  } else if (x1 == Tn) {
    logL_alt <- x1 * log(1)      # phat=1 -> log(1)=0
  } else {
    logL_alt <- x1 * log(phat) + x0 * log(1 - phat)
  }
  
  LRuc <- -2 * (logL_null - logL_alt)
  p_uc <- 1 - pchisq(LRuc, df = 1)
  
  # ---------- Christoffersen Independence (LRind) ----------
  # Transition counts:
  # n00: 0->0, n01: 0->1, n10: 1->0, n11: 1->1
  hit_lag <- hit[-Tn]
  hit_now <- hit[-1]
  
  n00 <- sum(hit_lag == 0 & hit_now == 0)
  n01 <- sum(hit_lag == 0 & hit_now == 1)
  n10 <- sum(hit_lag == 1 & hit_now == 0)
  n11 <- sum(hit_lag == 1 & hit_now == 1)
  
  # MLEs
  pi0 <- if ((n00 + n01) > 0) n01 / (n00 + n01) else 0
  pi1 <- if ((n10 + n11) > 0) n11 / (n10 + n11) else 0
  pi  <- if ((n01 + n11 + n00 + n10) > 0) (n01 + n11) / (n00 + n01 + n10 + n11) else 0
  
  # helper for safe log-likelihood of Bernoulli transitions
  loglik_bin <- function(n1, n0, p) {
    # n1 successes, n0 failures
    if (p == 0) {
      if (n1 > 0) return(-Inf) else return(0) # only valid if n1=0
    }
    if (p == 1) {
      if (n0 > 0) return(-Inf) else return(0) # only valid if n0=0
    }
    return(n1 * log(p) + n0 * log(1 - p))
  }
  
  # Null (independence): single pi
  logL0 <- loglik_bin(n01 + n11, n00 + n10, pi)
  
  # Alternative: two probabilities pi0 and pi1
  logL1 <- loglik_bin(n01, n00, pi0) + loglik_bin(n11, n10, pi1)
  
  LRind <- -2 * (logL0 - logL1)
  p_ind <- 1 - pchisq(LRind, df = 1)
  
  # ---------- Christoffersen Conditional Coverage (LRcc) ----------
  LRcc <- LRuc + LRind
  p_cc <- 1 - pchisq(LRcc, df = 2)
  
  list(
    T = Tn,
    violations = x1,
    violation_rate = phat,
    expected_rate = alpha,
    # Kupiec
    LRuc = LRuc, p_uc = p_uc,
    # Christoffersen
    n00 = n00, n01 = n01, n10 = n10, n11 = n11,
    LRind = LRind, p_ind = p_ind,
    LRcc = LRcc, p_cc = p_cc
  )
}


res_norm <- kupiec_christoffersen(out$actual_ret, out$VaR_95, alpha = 0.05)
res_norm



quantile_loss <- function(actual, VaR, alpha = 0.05) {
  ok <- is.finite(actual) & is.finite(VaR)
  r  <- actual[ok]
  v  <- VaR[ok]
  
  hit <- as.integer(r < v)   # 1 if violation
  
  loss <- (alpha - hit) * (r - v)
  
  return(loss)
}


ql_norm <- quantile_loss(out$actual_ret, out$VaR_95, alpha = 0.05)
mean_ql_norm <- mean(ql_norm)

mean_ql_norm

########################## lasso ###########################################
install.packages("glmnet")
library(glmnet)

r <- as.data.frame(r)
r <- na.omit(r)

y <- r$ret
X <- as.matrix(r[, c("ltr","tbl","dy","de","bm","tms","dfy","dfr","infl","ntis")])

n <- nrow(r)
train_size <- floor(0.8 * n)

X_train <- X[1:train_size, ]
y_train <- y[1:train_size]

X_test  <- X[(train_size+1):n, ]
y_test  <- y[(train_size+1):n]

set.seed(123)
cvfit <- cv.glmnet(
  x = X_train, y = y_train,
  alpha = 1,           # LASSO
  standardize = TRUE,  # glmnet scales X
  intercept = TRUE,
  nfolds = 10
)

lambda_best <- cvfit$lambda.min     # best CV MSE
# lambda_1se <- cvfit$lambda.1se    # more regularized (often more stable)

pred_ret <- as.vector(predict(cvfit, newx = X_test, s = lambda_best))
resid <- y_test - pred_ret

window <- 60
vol <- rep(NA_real_, length(resid))
for (i in seq_along(resid)) {
  if (i >= window) vol[i] <- sd(resid[(i-window+1):i])
}

out_lasso <- data.frame(
  date_index = (train_size+1):n,
  actual_ret = y_test,
  pred_ret   = pred_ret,
  resid      = resid,
  vol        = vol
)


alpha <- 0.05
z <- qnorm(alpha)

# Normal VaR
out_lasso$VaR_95 <- out_lasso$pred_ret + out_lasso$vol * z

VaR_95_lasso=out_lasso$VaR_95

res_kc_norm <- kupiec_christoffersen(out_lasso$actual_ret, out_lasso$VaR_95, alpha = 0.05)


quantile_loss <- function(actual, VaR, alpha = 0.05) {
  ok <- is.finite(actual) & is.finite(VaR)
  r  <- actual[ok]
  v  <- VaR[ok]
  hit <- as.integer(r < v)
  (alpha - hit) * (r - v)
}

ql_norm <- quantile_loss(out_lasso$actual_ret, out_lasso$VaR_95, alpha = 0.05)
mean_QL_norm = mean(ql_norm)
mean_QL_norm
#####################################
dev.new()
plot(cvfit$glmnet.fit, xvar="lambda", label=TRUE)

plot(cvfit)

coef(cvfit, s="lambda.min")






##################  Random Forest ################
# install.packages("randomForest")
library(randomForest)

r <- as.data.frame(r)
r <- na.omit(r)

y <- "ret"
x <- c("ltr","tbl","dy","de","bm","tms","dfy","dfr","infl","ntis")
n <- nrow(r)
train_size <- floor(0.8 * n)

train <- r[1:train_size, ]
test  <- r[(train_size+1):n, ]

set.seed(123)

rf_model <- randomForest(
  ret ~ ltr + tbl + dy + de + bm + tms + dfy + dfr + infl + ntis,
  data = train,
  ntree = 500,        # number of trees
  mtry = 3,           # sqrt(10) ≈ 3
  importance = TRUE
)

pred_ret <- predict(rf_model, newdata = test)
actual_ret <- test$ret
resid <- actual_ret - pred_ret

importance(rf_model)
varImpPlot(rf_model)

window <- 60

vol <- rep(NA_real_, length(resid))

for (i in seq_along(resid)) {
  if (i >= window) {
    vol[i] <- sd(resid[(i-window+1):i])
  }
}


alpha <- 0.05
z <- qnorm(alpha)

VaR_95 <- pred_ret + vol * z



res_rf_norm <- kupiec_christoffersen(actual_ret, VaR_95, alpha = 0.05)

res_rf_norm


ql_rf_norm <- quantile_loss(actual_ret, VaR_95, alpha = 0.05)

mean_ql_rf_norm <- mean(ql_rf_norm, na.rm = TRUE)

mean_ql_rf_norm

##########################################

# Required libraries
library(glmnet)
library(zoo)
library(ggplot2)

# Load data
data <- read.csv("Return.csv")

# First column = monthly returns
returns <- data[,1]
X <- as.matrix(data[,-1])

# Remove missing values
complete_rows <- complete.cases(cbind(returns, X))
returns <- returns[complete_rows]
X <- X[complete_rows,]

# Standardize predictors
X_scaled <- scale(X)

# Parameters
window_size <- 240   # 20 years monthly
alpha <- 0.05
z_05 <- qnorm(alpha)  # Gaussian 5% quantile (-1.645)

n <- length(returns)
VaR <- rep(NA, n)

# Rolling LASSO variance forecasting
for (t in (window_size+1):n) {
  
  y_train <- returns[(t-window_size):(t-1)]^2
  X_train <- X_scaled[(t-window_size):(t-1),]
  
  cv_fit <- cv.glmnet(X_train, y_train, alpha = 1)
  model <- glmnet(X_train, y_train, alpha = 1, lambda = cv_fit$lambda.min)
  
  sigma2_hat <- predict(model, X_scaled[t,,drop=FALSE])
  sigma_hat <- sqrt(pmax(sigma2_hat, 1e-10))
  
  VaR[t] <- -z_05 * sigma_hat
}

# VaR threshold in returns space
VaR_threshold <- -VaR

# Exceedances
exceed <- returns < VaR_threshold

# Create dataframe for plotting
df_plot <- data.frame(
  time = 1:n,
  returns = returns,
  VaR = VaR_threshold,
  exceed = exceed
)

# Plot
ggplot(df_plot, aes(x = time)) +
  geom_line(aes(y = returns), color = "steelblue", linewidth = 0.6) +
  geom_line(aes(y = VaR), color = "darkred", linewidth = 0.8) +
  geom_point(data = subset(df_plot, exceed == TRUE),
             aes(y = returns),
             color = "black",
             shape = 4,
             size = 2) +
  labs(title = "Monthly Returns and 95% VaR (LASSO-based)",
       x = "Time (Months)",
       y = "Return") +
  theme_minimal()
























































































































