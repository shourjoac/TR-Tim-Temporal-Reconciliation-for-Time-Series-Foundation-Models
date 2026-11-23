# Preprocessing log

Dataset: `uci_electricity`

## 1. load_raw

**Why:** The raw file holds 15-minute average power (kW) for 370 clients; we verified its format before use.

- **file:** LD2011_2014.txt
- **rows:** 140256
- **clients:** 370
- **first_timestamp:** 2011-01-01 00:15:00
- **last_timestamp:** 2015-01-01 00:00:00
- **separator:** ;
- **decimal_separator:** ,
- **timestamp_convention:** end of 15-minute interval (first row 00:15, last row midnight)
- **readings_per_day_all_96:** True
- **any_missing_values:** False

## 2. filter_dates

**Why:** 2011 is dropped because many clients only joined during 2011 and show placeholder zeros before that.

- **start:** 2012-01-01
- **end:** 2014-12-31
- **rows_before:** 140256
- **rows_after:** 105216
- **first_timestamp:** 2012-01-01 00:15:00
- **last_timestamp:** 2015-01-01 00:00:00

## 3. fix_dst_march

**Why:** On the spring DST day the clock skips 1-2 am, so the file stores zeros; we replace those zeros by linear interpolation from the neighbouring readings.

- **affected_row_times:** 01:00, 01:15, 01:30, 01:45
- **days_fixed:** 2012-03-25, 2013-03-31, 2014-03-30
- **zero_values_replaced_per_day:** {'2012-03-25': 1001, '2013-03-31': 965, '2014-03-30': 1009}
- **rule:** only exact zeros are replaced; clients whose meters were not zeroed are left unchanged

## 4. fix_dst_october

**Why:** On the autumn DST day the hour 1-2 am happens twice and the file stores both hours in one, so we halve those readings.

- **affected_row_times:** 01:00, 01:15, 01:30, 01:45
- **days_fixed:** 2012-10-28, 2013-10-27, 2014-10-26
- **median_ratio_to_neighbouring_hours_before_fix:** {'2012-10-28': 1.94, '2013-10-27': 1.94, '2014-10-26': 1.94}
- **rule:** all clients are halved, as described in the UCI documentation

## 5. convert_kw_to_kwh

**Why:** Values are average power over 15 minutes; dividing by 4 gives energy (kWh), which can be summed over time.

- **divided_by:** 4

## 6. filter_clients

**Why:** Clients whose daily total is zero on more than 1% of days are dropped, because zero days signal a client that had not started, had left, or had a faulty meter.

- **max_zero_day_fraction:** 0.01
- **clients_before:** 370
- **clients_after:** 316
- **clients_with_no_zero_days:** 290
- **dropped_clients:** MT_012, MT_015, MT_024, MT_030, MT_032, MT_033, MT_039, MT_041, MT_092, MT_106, MT_107, MT_108, MT_109, MT_110, MT_111, MT_112, MT_113, MT_115, MT_116, MT_117, MT_120, MT_121, MT_122, MT_127, MT_131, MT_132, MT_133, MT_134, MT_144, MT_152, MT_160, MT_165, MT_167, MT_170, MT_173, MT_177, MT_178, MT_179, MT_181, MT_184, MT_185, MT_186, MT_223, MT_224, MT_255, MT_288, MT_289, MT_305, MT_308, MT_322, MT_332, MT_337, MT_347, MT_370

## 7. select_clients

**Why:** All clients that pass the zero-day filter are used, to make results less sensitive to a few unusual clients.

- **n_clients_setting:** None
- **clients_used:** 316
- **client_ids:** MT_001, MT_002, MT_003, MT_004, MT_005, MT_006, MT_007, MT_008, MT_009, MT_010, MT_011, MT_013, MT_014, MT_016, MT_017, MT_018, MT_019, MT_020, MT_021, MT_022, MT_023, MT_025, MT_026, MT_027, MT_028, MT_029, MT_031, MT_034, MT_035, MT_036, MT_037, MT_038, MT_040, MT_042, MT_043, MT_044, MT_045, MT_046, MT_047, MT_048, MT_049, MT_050, MT_051, MT_052, MT_053, MT_054, MT_055, MT_056, MT_057, MT_058, MT_059, MT_060, MT_061, MT_062, MT_063, MT_064, MT_065, MT_066, MT_067, MT_068, MT_069, MT_070, MT_071, MT_072, MT_073, MT_074, MT_075, MT_076, MT_077, MT_078, MT_079, MT_080, MT_081, MT_082, MT_083, MT_084, MT_085, MT_086, MT_087, MT_088, MT_089, MT_090, MT_091, MT_093, MT_094, MT_095, MT_096, MT_097, MT_098, MT_099, MT_100, MT_101, MT_102, MT_103, MT_104, MT_105, MT_114, MT_118, MT_119, MT_123, MT_124, MT_125, MT_126, MT_128, MT_129, MT_130, MT_135, MT_136, MT_137, MT_138, MT_139, MT_140, MT_141, MT_142, MT_143, MT_145, MT_146, MT_147, MT_148, MT_149, MT_150, MT_151, MT_153, MT_154, MT_155, MT_156, MT_157, MT_158, MT_159, MT_161, MT_162, MT_163, MT_164, MT_166, MT_168, MT_169, MT_171, MT_172, MT_174, MT_175, MT_176, MT_180, MT_182, MT_183, MT_187, MT_188, MT_189, MT_190, MT_191, MT_192, MT_193, MT_194, MT_195, MT_196, MT_197, MT_198, MT_199, MT_200, MT_201, MT_202, MT_203, MT_204, MT_205, MT_206, MT_207, MT_208, MT_209, MT_210, MT_211, MT_212, MT_213, MT_214, MT_215, MT_216, MT_217, MT_218, MT_219, MT_220, MT_221, MT_222, MT_225, MT_226, MT_227, MT_228, MT_229, MT_230, MT_231, MT_232, MT_233, MT_234, MT_235, MT_236, MT_237, MT_238, MT_239, MT_240, MT_241, MT_242, MT_243, MT_244, MT_245, MT_246, MT_247, MT_248, MT_249, MT_250, MT_251, MT_252, MT_253, MT_254, MT_256, MT_257, MT_258, MT_259, MT_260, MT_261, MT_262, MT_263, MT_264, MT_265, MT_266, MT_267, MT_268, MT_269, MT_270, MT_271, MT_272, MT_273, MT_274, MT_275, MT_276, MT_277, MT_278, MT_279, MT_280, MT_281, MT_282, MT_283, MT_284, MT_285, MT_286, MT_287, MT_290, MT_291, MT_292, MT_293, MT_294, MT_295, MT_296, MT_297, MT_298, MT_299, MT_300, MT_301, MT_302, MT_303, MT_304, MT_306, MT_307, MT_309, MT_310, MT_311, MT_312, MT_313, MT_314, MT_315, MT_316, MT_317, MT_318, MT_319, MT_320, MT_321, MT_323, MT_324, MT_325, MT_326, MT_327, MT_328, MT_329, MT_330, MT_331, MT_333, MT_334, MT_335, MT_336, MT_338, MT_339, MT_340, MT_341, MT_342, MT_343, MT_344, MT_345, MT_346, MT_348, MT_349, MT_350, MT_351, MT_352, MT_353, MT_354, MT_355, MT_356, MT_357, MT_358, MT_359, MT_360, MT_361, MT_362, MT_363, MT_364, MT_365, MT_366, MT_367, MT_368, MT_369

## 8. aggregate

**Why:** Totals are formed by summing energy: hourly = 4 quarter-hours, daily = 24 hours, weekly = 7 days (Monday to Sunday, labelled by the Monday).

- **hourly_rows:** 26304
- **hourly_range:** 2012-01-01 00:00:00 .. 2014-12-31 23:00:00
- **daily_rows:** 1096
- **daily_range:** 2012-01-01 .. 2014-12-31
- **weekly_rows:** 156
- **weekly_range:** 2012-01-02 .. 2014-12-22
- **partial_weeks_dropped:** weeks with fewer than 7 days at the start/end

## 9. check_coherence

**Why:** The actual data must be temporally coherent (hours add up to days, days to weeks) so that forecast incoherence can be measured against it.

- **passed:** True
- **max_abs_diff_hourly_vs_daily:** 0.0
- **max_abs_diff_daily_vs_weekly:** 0.0

## 10. save

**Why:** The cleaned tables are saved so that all later steps start from the same data.

- **folder:** data/processed/uci_electricity
- **files:** hourly.parquet, daily.parquet, weekly.parquet
