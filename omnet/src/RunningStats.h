// SPDX-License-Identifier: MIT
// Running means (Welford's algorithm) of samples taken after the warm-up period.
#pragma once

class RunningStats
{
  public:
    explicit RunningStats(double warmup = 0) : warmup(warmup) {}
    void update(double time, double x)
    {
        if (time < warmup)
            return;
        n++;
        meanValue += (x - meanValue) / n;
    }
    double mean() const { return meanValue; }
    long long count() const { return n; }

  private:
    double warmup, meanValue = 0;
    long long n = 0;
};

// The same for the times between consecutive events.
class RunningInterStats
{
  public:
    explicit RunningInterStats(double warmup = 0) : stats(warmup) {}
    void update(double time)
    {
        if (!first)
            stats.update(time, time - last);
        first = false;
        last = time;
    }
    double mean() const { return stats.mean(); }
    long long count() const { return stats.count(); }

  private:
    RunningStats stats;
    double last = 0;
    bool first = true;
};
