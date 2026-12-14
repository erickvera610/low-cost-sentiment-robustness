/* Weighted area under the ROC curve for many rows of resampling weights (Paper A, code/sa_bootstrap.py).
 *
 * W      B x n matrix of document weights (row-major, float)
 * order  the n documents in ascending order of their score
 * gid    tie-group number of every position in that order (documents with equal scores share a group)
 * ypos   1 for a positive document, 0 for a negative one (indexed by document)
 * out    B values: the probability that a positive document scores higher than a negative one, ties counted half
 *
 * Build: gcc -O3 -march=native -shared -fPIC -o auc_boot.so auc_boot.c
 */
void auc_boot(const float *W, int B, int n, const int *order, const int *gid, const unsigned char *ypos, double *out)
{
    for (int b = 0; b < B; b++) {
        const float *w = W + (long)b * n;
        double num = 0.0, below = 0.0, totp = 0.0, gp = 0.0, gn = 0.0;
        for (int k = 0; k < n; k++) {
            int i = order[k];
            if (ypos[i]) gp += w[i]; else gn += w[i];
            if (k == n - 1 || gid[k + 1] != gid[k]) {
                num += gp * (below + 0.5 * gn);
                below += gn;
                totp += gp;
                gp = 0.0;
                gn = 0.0;
            }
        }
        out[b] = (totp > 0.0 && below > 0.0) ? num / (totp * below) : 0.5;
    }
}
