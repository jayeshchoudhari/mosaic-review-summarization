select
  bi.ItineraryItemId,
  bi.ProductCode,
  bi.GrossBookingUSD,
  bi.IsRNPL,
  LastTravelDate, 
  FirstTransactionDate,
  date_diff(LastTravelDate, FirstTransactionDate, day) as days_to_travel,
  pac.VIGroupName,
  pac.VIDestinationId,
  pac.RetailPriceFromUSD,
  bi.IsCancelled,
  bc.ExpChannelRollUp as Channel
from `avr-warehouse.ATTRData.vwBookingItem` bi
left join `avr-warehouse.ATTRData.vwProductAttributeCurrent` pac on pac.ProductCode = bi.ProductCode
left join `avr-warehouse.SharedDimensions.vwDimBusinessChannel` bc on bc.MCID = bi.MCID
where 
  lower(bi.OrgCode) = 'vi' and
  LastTravelDate between 
    date_sub(current_date(), interval {look_back_start} day) and 
    date_sub(current_date(), interval {look_back_end} day)