SELECT
    ra.kaisai_nen || ra.kaisai_tsukihi || ra.keibajo_code || ra.kaisai_kai || ra.kaisai_nichime || ra.race_bango AS race_id,
    ra.kaisai_nen AS year,
    ra.kaisai_tsukihi AS month_day,
    ra.keibajo_code AS place_code,
    ra.kaisai_nichime::integer AS kaisai_day,
    ra.course_kubun AS course_kubun,
    ra.race_bango::integer AS race_num,
    ra.kyosomei_hondai AS race_name,
    ra.kyori::integer AS distance,
    ra.track_code AS track_code,
    ra.babajotai_code_shiba AS turf_cond,
    ra.babajotai_code_dirt AS dirt_cond,
    ra.tenko_code AS weather,
    ra.grade_code AS grade_code,
    ra.kyoso_joken_code AS class_code,
    ra.juryo_shubetsu_code AS weight_type,
    ra.shusso_tosu::integer AS head_count,
    ra.zenhan_3f::numeric / 10.0 AS front_3f,
    ra.kohan_3f::numeric / 10.0 AS race_last_3f,

    se.ketto_toroku_bango AS horse_id,
    se.bamei AS horse_name,
    se.wakuban::integer AS bracket_num,
    se.umaban::integer AS horse_num,
    se.seibetsu_code AS sex_code,
    se.barei::integer AS age,
    se.futan_juryo::numeric / 10.0 AS impost,
    se.kishu_code AS jockey_id,
    se.chokyoshi_code AS trainer_id,
    NULLIF(TRIM(se.bataiju), '')::integer AS horse_weight,
    se.zogen_fugo || NULLIF(TRIM(se.zogen_sa), '') AS weight_diff,
    se.kyakushitsu_hantei AS running_style,
    se.ijo_kubun_code AS ijo_kubun_code,

    um.ketto_joho_01a AS sire_id,
    um.ketto_joho_05a AS bms_id,

    se.kakutei_chakujun::integer AS rank,
    se.soha_time AS finish_time_raw,
    se.time_sa AS time_diff_raw,
    se.kohan_3f::numeric / 10.0 AS last_3f,
    se.corner_1::integer AS corner_1,
    se.corner_2::integer AS corner_2,
    se.corner_3::integer AS corner_3,
    se.corner_4::integer AS corner_4,
    se.tansho_odds::numeric / 10.0 AS odds

FROM jvd_ra ra
INNER JOIN jvd_se se
    ON ra.kaisai_nen = se.kaisai_nen
    AND ra.kaisai_tsukihi = se.kaisai_tsukihi
    AND ra.keibajo_code = se.keibajo_code
    AND ra.kaisai_kai = se.kaisai_kai
    AND ra.kaisai_nichime = se.kaisai_nichime
    AND ra.race_bango = se.race_bango
LEFT JOIN jvd_um um
    ON se.ketto_toroku_bango = um.ketto_toroku_bango

WHERE
    ra.kaisai_nen >= '2016'
    AND ra.keibajo_code BETWEEN '01' AND '10'
    AND ra.track_code < '50'
    AND ra.kyoso_joken_code IN ('010', '016', '999')
    AND se.kakutei_chakujun ~ '^[0-9]+$'
    AND se.kakutei_chakujun::integer >= 1

ORDER BY
    ra.kaisai_nen ASC,
    ra.kaisai_tsukihi ASC,
    ra.keibajo_code ASC,
    ra.race_bango ASC,
    se.umaban ASC;
