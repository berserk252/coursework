"""Причинный фон ветки YOLO и проверка кандидата долгой остановки.

Для обучения используются только свежие детекции этой ветки. Все рамки машин,
включая неподвижные, исключаются. Неизвестный фон остаётся неизвестным.
Автокалибровка дороги из записанного окна сюда изображения не передаёт.
"""
import math
import warnings

import numpy as np

from bg_model import BackgroundModel


def vehicle_region(vehicle, shape, use_mask=True):
    if use_mask and vehicle.mask is not None:
        return np.asarray(vehicle.mask, dtype=bool)
    region=np.zeros(shape,bool)
    x1,y1=np.clip(np.floor(vehicle.box[:2]).astype(int),0,[shape[1],shape[0]])
    x2,y2=np.clip(np.ceil(vehicle.box[2:]).astype(int),0,[shape[1],shape[0]])
    region[y1:y2,x1:x2]=True
    return region


class TrackBackground(BackgroundModel):
    """BackgroundModel со строгим исключением занятых образцов при старте.

    Родительский медианный запуск подходит оптическому потоку, где кузов может
    содержать неподвижные точки. Здесь известна полная рамка транспорта, поэтому
    каждый занятый образец исключается и из медианы, и из счётчика наблюдений.
    """
    def __init__(self, sample_hz, road, delay_s=12., min_s=2., foreground_fraction=.25):
        rate=min(float(sample_hz),5.)
        step=max(1,round(float(sample_hz)/rate))
        actual_rate=float(sample_hz)/step
        super().__init__(sample_hz,np.asarray(road,bool),delay_s=delay_s,
                         rate_hz=rate,min_cnt=max(1,math.ceil(min_s*actual_rate)))
        self.foreground_fraction=float(foreground_fraction)
        self.delay_s=float(delay_s)
        self.min_s=float(min_s)
        self.samples=0

    def _bootstrap(self):
        initial=list(self.ring)[:self.bootstrap_n]
        samples=np.stack([g for g,_ in initial])
        still=np.stack([s for _,s in initial])&self.road[None]
        values=np.where(still,samples,np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            center=np.nanmedian(values,axis=0)
        selected=still&(np.abs(samples-center[None])<=self.std_max)
        count=selected.sum(axis=0).astype(np.float32)
        mean=np.where(selected,samples,0).sum(axis=0)/np.maximum(count,1)
        variance=np.where(selected,(samples-mean[None])**2,0).sum(axis=0)/np.maximum(count,1)
        self.bg[:]=mean;self.cnt[:]=count;self.var[:]=variance

    def _recover_empty(self,gray,still,frame):
        # Строгое обучение только незанятых участков уже исключает известные
        # кузова. Автозамену устойчивого фона не используем: ошибка детекции
        # не должна постепенно превращать стоящую машину в пустой асфальт.
        return

    def observe(self,gray,vehicles):
        occupied=np.zeros(self.road.shape,bool)
        for vehicle in vehicles:
            occupied|=vehicle_region(vehicle,self.road.shape,use_mask=False)
        self.update(gray,occupied,occupied)
        self.samples+=1

    def evidence(self,gray,vehicles):
        occupied=np.zeros(self.road.shape,bool)
        for vehicle in vehicles:
            occupied|=vehicle_region(vehicle,self.road.shape,use_mask=False)
        foreground,known=self.foreground(gray,still_ref=~occupied)
        for vehicle in vehicles:
            region=vehicle_region(vehicle,self.road.shape)&self.road
            count=int(region.sum());good=region&known;known_count=int(good.sum())
            fraction=known_count/count if count else 0.
            ready=known_count>=20 and fraction>=.5
            difference=float(foreground[good].mean()) if ready else None
            raw=bool(vehicle.motion.prolonged_stop_candidate)
            supported=bool(ready and difference>=self.foreground_fraction)
            candidate=raw and supported
            if not vehicle.motion.prior_motion:status='prior_motion_unconfirmed'
            elif not raw:status='stop_duration_pending'
            elif not ready:status='background_unconfirmed'
            elif not supported:status='background_matches_empty_road'
            else:status='prolonged_stop_foreground_candidate'
            vehicle.evidence={'known_fraction':fraction,'foreground_fraction':difference,
                              'background_ready':ready,'background_supported':supported,
                              'incident_candidate':candidate,'status':status}
        return foreground,known
