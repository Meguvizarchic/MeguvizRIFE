// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#include <meguviz/rife.h>
#include <stdio.h>
int main(void) {
    MgrModel *model = 0;
    MgrModelDesc desc = {0};
    desc.header = (MgcHeader)MGC_HEADER_INIT(MgrModelDesc);
    if (mgr_model_create(0, &desc, &model) != MGC_INVALID_ARGUMENT || model) return 1;
    puts("installed RIFE C ABI linked; invalid model correctly rejected");
    return 0;
}
